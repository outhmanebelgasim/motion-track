"""Minimal command-line demonstration of video input and object selection."""

import argparse

import cv2

from core.video import (
    ROI,
    VideoError,
    VideoReader,
    extract_roi,
    graphical_preview_available,
    select_roi_opencv,
    to_grayscale,
    validate_roi,
)


def main(argv: list[str] | None = None) -> int:
    """Inspect the first video frame and select one object."""
    parser = argparse.ArgumentParser(description="MotionTrack — démonstration vidéo")
    parser.add_argument("--video", help="Chemin d'une vidéo locale")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument(
        "--headless", action="store_true", help="Désactiver les fenêtres"
    )
    args = parser.parse_args(argv)
    if not args.video:
        parser.print_help()
        return 0

    try:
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
