"""Minimal command-line demonstration of video input and object selection."""

import argparse
import math
from pathlib import Path

import cv2

from config import HSV_MAGNITUDE_SCALE
from core.optical_flow import (
    TranslationResult,
    calculate_farneback,
    detect_features,
    estimate_translation,
    extract_flow_vectors,
    track_lucas_kanade,
)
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
from visualization.overlays import (
    dense_flow_hsv,
    draw_dense_vectors,
    draw_feature_points,
    draw_lk_arrows,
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


def main(argv: list[str] | None = None) -> int:
    """Inspect the first video frame and select one object."""
    parser = argparse.ArgumentParser(description="MotionTrack — démonstration vidéo")
    parser.add_argument("--video", help="Chemin d'une vidéo locale")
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
        "--output-dir", type=Path, help="Dossier des images de démonstration"
    )
    parser.add_argument(
        "--magnitude-scale",
        type=float,
        default=HSV_MAGNITUDE_SCALE,
        help="Amplitude (px) correspondant à la luminosité HSV maximale",
    )
    args = parser.parse_args(argv)
    if not args.video:
        parser.print_help()
        return 0

    try:
        if args.output_dir and not args.algorithm:
            raise ValueError("--output-dir nécessite --algorithm.")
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
