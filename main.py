"""Minimal command-line demonstration of video input and object selection."""

import argparse
import math
from pathlib import Path

import cv2

from config import APP_VERSION, HSV_MAGNITUDE_SCALE
from core.motion_analysis import AnalysisResult
from core.optical_flow import (
    TranslationResult,
    calculate_farneback,
    detect_features,
    estimate_translation,
    extract_flow_vectors,
    track_lucas_kanade,
)
from core.pipeline import analyze_video
from core.video import (
    ROI,
    VideoError,
    VideoReader,
    create_roi_mask,
    extract_roi,
    graphical_preview_available,
    select_roi_opencv,
    to_grayscale,
    validate_roi,
)
from experiments.evaluation import (
    SCENARIO_IDS,
    run_experiments,
    run_repeated_experiments,
)
from visualization.exports import export_analysis
from visualization.overlays import (
    dense_flow_hsv,
    draw_dense_vectors,
    draw_feature_points,
    draw_lk_arrows,
    draw_trajectory_overlay,
)


def _report_translation(name: str, result: TranslationResult) -> None:
    """Print a translation result without inventing values on failure."""
    print(f"{name} — statut : {result.status}")
    if result.dx is not None:
        print(f"{name} — dx : {result.dx:.3f} px")
        print(f"{name} — dy : {result.dy:.3f} px")
        print(f"{name} — amplitude : {result.magnitude:.3f} px")
    else:
        print(f"{name} — déplacement : indisponible")


def _report_analysis(result: AnalysisResult) -> None:
    """Print one algorithm's full-video statistics."""

    def position_text(position: tuple[float, float] | None) -> str:
        return (
            f"({position[0]:.3f}, {position[1]:.3f}) px"
            if position is not None
            else "indisponible"
        )

    def number_text(value: float | None, unit: str) -> str:
        return f"{value:.3f} {unit}" if value is not None else "indisponible"

    print(f"\n{result.algorithm} — statut : {result.status}")
    print(f"Position initiale : {position_text(result.initial_position)}")
    print(f"Position finale : {position_text(result.final_position)}")
    print(f"Vitesse moyenne : {number_text(result.average_speed, 'px/s')}")
    print(f"Vitesse maximale : {number_text(result.maximum_speed, 'px/s')}")
    print(f"Distance parcourue : {result.traveled_distance:.3f} px")
    print(f"Déplacement global : {number_text(result.global_displacement, 'px')}")
    print(f"Images traitées : {result.processed_frames}")
    print(f"Mesures valides : {result.valid_measurements}")
    print(f"Échecs de suivi : {result.tracking_failures}")
    intervals = result.processed_frames - 1
    rate = (
        f"{100 * result.valid_measurements / intervals:.1f} %"
        if intervals
        else "indisponible"
    )
    print(f"Taux de suivi : {rate}")


def main(argv: list[str] | None = None) -> int:
    """Inspect the first video frame and select one object."""
    parser = argparse.ArgumentParser(description="MotionTrack — démonstration vidéo")
    parser.add_argument(
        "--version",
        action="version",
        version=f"MotionTrack {APP_VERSION}",
    )
    parser.add_argument("--video", help="Chemin d'une vidéo locale")
    parser.add_argument(
        "--gui", action="store_true", help="Ouvrir l'application de bureau PySide6"
    )
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument(
        "--headless", action="store_true", help="Désactiver les fenêtres"
    )
    parser.add_argument(
        "--algorithm",
        choices=("lucas-kanade", "farneback", "both"),
        help="Estimer le mouvement entre les deux premières images",
    )
    parser.add_argument(
        "--full-analysis",
        action="store_true",
        help="Analyser toutes les images avec un état de suivi par algorithme",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Dossier des images de démonstration"
    )
    parser.add_argument(
        "--magnitude-scale",
        type=float,
        default=HSV_MAGNITUDE_SCALE,
        help="Amplitude (px) correspondant à la luminosité HSV maximale",
    )
    parser.add_argument(
        "--experiment",
        choices=(*SCENARIO_IDS, "all"),
        help="Exécuter un scénario scientifique reproductible",
    )
    parser.add_argument("--seed", type=int, help="Graine synthétique (défaut : 17)")
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        help="Répéter tous les scénarios pour plusieurs graines distinctes",
    )
    parser.add_argument(
        "--export-figures", action="store_true", help="Exporter les figures"
    )
    parser.add_argument(
        "--export-csv", action="store_true", help="Exporter les mesures CSV"
    )
    parser.add_argument(
        "--export-json", action="store_true", help="Exporter le résumé JSON"
    )
    parser.add_argument(
        "--export-video", action="store_true", help="Exporter les vidéos annotées"
    )
    parser.add_argument(
        "--export-all", action="store_true", help="Exporter tous les résultats"
    )
    args = parser.parse_args(argv)
    export_requested = any(
        (
            args.export_figures,
            args.export_csv,
            args.export_json,
            args.export_video,
            args.export_all,
        )
    )
    if args.gui:
        if (
            args.video
            or args.experiment
            or args.headless
            or args.seeds
            or export_requested
        ):
            parser.error("--gui ne peut pas être combiné aux commandes CLI.")
        from gui.window import launch_gui

        return launch_gui()
    if args.experiment:
        if (
            args.video
            or args.roi
            or args.algorithm
            or args.full_analysis
            or (args.seeds and args.seed is not None)
        ):
            parser.error("--experiment ne peut pas être combiné aux options vidéo.")
        destination = args.output_dir or Path("outputs/metrics/experiments")
        if export_requested and not args.export_all:
            parser.error(
                "Les expériences utilisent --export-all pour l'export complet."
            )
        try:
            if args.seeds:
                if args.experiment != "all":
                    parser.error("--seeds nécessite --experiment all.")
                summary = run_repeated_experiments(
                    destination, args.seeds, full_export=args.export_all
                )
                for row in summary:
                    label = (
                        f"{row['experiment_id']}/{row['variant']} — "
                        f"{row['algorithm']}"
                    )
                    if row["qualitative_only"]:
                        print(f"{label} : observation qualitative uniquement")
                        continue
                    epe = row["mean_endpoint_error_mean"]
                    spread = row["mean_endpoint_error_sample_sd"]
                    error_text = "NA" if epe is None else f"{epe:.4f}"
                    if spread is not None:
                        error_text += f" ± {spread:.4f}"
                    coverage = row["valid_measurement_coverage"]
                    coverage_text = (
                        f"{100 * coverage:.1f} %"
                        if coverage is not None
                        else "indisponible"
                    )
                    print(
                        f"{label} : EPE {error_text} px, couverture "
                        f"{coverage_text}"
                    )
                print(f"Synthèse multi-graines enregistrée : {destination}")
                return 0
            rows = run_experiments(
                args.experiment,
                destination,
                args.seed if args.seed is not None else 17,
                full_export=args.export_all,
            )
        except (ValueError, FileExistsError, OSError, VideoError) as exc:
            parser.error(str(exc))
        for row in rows:
            label = f"{row['experiment_id']}/{row['variant']} — {row['algorithm']}"
            if row["qualitative_only"]:
                print(f"{label} : observation qualitative uniquement")
            else:
                error = row["mean_endpoint_error"]
                rate = 100 * row["tracking_success_rate"]
                error_text = f"{error:.3f}" if error is not None else "NA"
                print(f"{label} : suivi {rate:.1f} %, EPE {error_text} px")
        print(f"Résultats enregistrés : {destination}")
        return 0
    if args.seeds:
        parser.error("--seeds nécessite --experiment all.")
    if not args.video:
        parser.print_help()
        return 0

    try:
        if export_requested and (not args.full_analysis or args.output_dir is None):
            raise ValueError("Les exports nécessitent --full-analysis et --output-dir.")
        if args.output_dir and not (args.algorithm or args.full_analysis):
            raise ValueError("--output-dir nécessite --algorithm ou --full-analysis.")
        if not math.isfinite(args.magnitude_scale) or args.magnitude_scale <= 0:
            raise ValueError("--magnitude-scale doit être positif.")
        with VideoReader(args.video) as reader:
            metadata = reader.metadata
            print(f"Fichier : {metadata.filename}")
            print(f"Dimensions : {metadata.width} × {metadata.height} pixels")
            print(
                f"FPS : {metadata.fps if metadata.fps is not None else 'indisponible'}"
            )
            count = metadata.frame_count
            print(f"Nombre d'images : {count if count is not None else 'indisponible'}")
            duration = metadata.duration_seconds
            print(
                f"Durée : {duration:.3f} s"
                if duration is not None
                else "Durée : indisponible"
            )

            frame = reader.first_frame()
            if args.roi is not None:
                roi = validate_roi(ROI(*args.roi), frame)
            elif args.headless:
                raise ValueError("--roi est obligatoire avec --headless.")
            else:
                roi = select_roi_opencv(frame)

            grayscale = to_grayscale(frame)
            selected = extract_roi(frame, roi)
            print(
                f"ROI : x={roi.x}, y={roi.y}, largeur={roi.width}, hauteur={roi.height}"
            )
            print(f"Image grise : {grayscale.shape[1]} × {grayscale.shape[0]} pixels")

            if args.full_analysis:
                reader.close()  # The pipeline owns its own incremental capture.
                results = analyze_video(args.video, roi, args.algorithm or "both")
                images = {}
                for result in results.values():
                    _report_analysis(result)
                    images[f"trajectory_{result.algorithm}.png"] = (
                        draw_trajectory_overlay(result)
                    )
                if export_requested:
                    generated = export_analysis(
                        args.video,
                        roi,
                        results,
                        args.output_dir,
                        figures=args.export_figures or args.export_all,
                        csv=args.export_csv or args.export_all,
                        json_summary=args.export_json or args.export_all,
                        videos=args.export_video or args.export_all,
                    )
                    for name in generated:
                        print(f"Fichier exporté : {args.output_dir / name}")
                    return 0
                if args.output_dir:
                    args.output_dir.mkdir(parents=True, exist_ok=True)
                    destinations = {name: args.output_dir / name for name in images}
                    existing = [path for path in destinations.values() if path.exists()]
                    if existing:
                        raise ValueError(f"Fichier déjà présent : {existing[0]}")
                    for name, image in images.items():
                        destination = destinations[name]
                        if not cv2.imwrite(str(destination), image):
                            raise VideoError(
                                f"Impossible d'enregistrer : {destination}"
                            )
                        print(f"Image enregistrée : {destination}")
                if not args.headless and graphical_preview_available():
                    try:
                        for name, image in images.items():
                            cv2.imshow(f"MotionTrack - {name}", image)
                        cv2.waitKey(0)
                    finally:
                        cv2.destroyAllWindows()
                return 0

            visuals = {}
            if args.algorithm:
                reader.read_frame()  # Consume the cached first frame.
                current_frame = reader.read_frame()
                if current_frame is None:
                    raise VideoError("Une deuxième image décodable est nécessaire.")
                current_gray = to_grayscale(current_frame)
                if current_gray.shape != grayscale.shape:
                    raise VideoError("Les dimensions des images ont changé.")
                mask = create_roi_mask(frame, roi)
                points = detect_features(grayscale, mask)
                print(f"Points Shi–Tomasi détectés : {len(points)}")
                visuals["feature_points.png"] = draw_feature_points(frame, points)

                if args.algorithm in ("lucas-kanade", "both"):
                    sparse = track_lucas_kanade(grayscale, current_gray, points)
                    translation = estimate_translation(sparse.vectors)
                    print(
                        f"Lucas–Kanade — points suivis valides : {sparse.valid_points}"
                    )
                    _report_translation("Lucas–Kanade", translation)
                    visuals["lucas_kanade.png"] = draw_lk_arrows(
                        current_frame, sparse.previous_points, sparse.current_points
                    )

                if args.algorithm in ("farneback", "both"):
                    flow = calculate_farneback(grayscale, current_gray)
                    vectors = extract_flow_vectors(flow, mask)
                    translation = estimate_translation(vectors)
                    print(f"Farnebäck — vecteurs valides dans la ROI : {len(vectors)}")
                    _report_translation("Farnebäck", translation)
                    visuals["farneback_vectors.png"] = draw_dense_vectors(
                        current_frame, flow, mask
                    )
                    visuals["farneback_hsv.png"] = dense_flow_hsv(
                        flow, args.magnitude_scale
                    )
                    print(f"Échelle HSV : {args.magnitude_scale:g} px")

            if args.output_dir:
                args.output_dir.mkdir(parents=True, exist_ok=True)
                existing = [
                    args.output_dir / name
                    for name in visuals
                    if (args.output_dir / name).exists()
                ]
                if existing:
                    raise ValueError(f"Fichier déjà présent : {existing[0]}")
                for filename, image in visuals.items():
                    destination = args.output_dir / filename
                    if not cv2.imwrite(str(destination), image):
                        raise VideoError(f"Impossible d'enregistrer : {destination}")
                    print(f"Image enregistrée : {destination}")

            if not args.headless and graphical_preview_available():
                annotated = frame.copy()
                cv2.rectangle(
                    annotated,
                    (roi.x, roi.y),
                    (roi.x + roi.width - 1, roi.y + roi.height - 1),
                    (0, 255, 0),
                    2,
                )
                try:
                    cv2.imshow("MotionTrack - objet selectionne", annotated)
                    cv2.imshow("MotionTrack - ROI", selected)
                    for filename, image in visuals.items():
                        cv2.imshow(f"MotionTrack - {filename}", image)
                    cv2.waitKey(0)
                finally:
                    cv2.destroyAllWindows()
            elif not args.headless:
                print("Aperçu indisponible : aucun affichage OpenCV détecté.")
    except (VideoError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
