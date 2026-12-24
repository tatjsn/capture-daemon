"""End-to-end demo: connect, preprocess, classify and observe state changes."""

from __future__ import annotations

import argparse
import logging
import time

from agent.observation import ObservationPipeline
from classifier.fastai_classifier import FastaiClassifier
from classifier.placeholder import PlaceholderClassifier
from pipeline.client import FrameClient
from pipeline.metrics import Metrics
from pipeline.preprocessing import PreprocessConfig, Preprocessor
from pipeline.state_detector import StateDetector

logger = logging.getLogger("pipeline.demo")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the classification observation pipeline")
    parser.add_argument("--socket", default="/tmp/capture-daemon.sock")
    parser.add_argument(
        "--classifier",
        choices=["placeholder", "fastai"],
        default="placeholder",
    )
    parser.add_argument("--model-path", default=None, help="Exported fastai learner for --classifier fastai")
    parser.add_argument("--width", type=int, default=224, help="Preprocess width (0 = no resize)")
    parser.add_argument("--height", type=int, default=224, help="Preprocess height (0 = no resize)")
    parser.add_argument("--color-order", choices=["RGB", "BGR"], default="RGB")
    parser.add_argument("--grayscale", action="store_true")
    parser.add_argument("--confidence-threshold", type=float, default=0.0)
    parser.add_argument("--log-interval", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=None)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.classifier == "fastai":
        classifier = FastaiClassifier(model_path=args.model_path)
        if args.model_path is not None:
            classifier.load_model()
    else:
        classifier = PlaceholderClassifier()

    if args.width == 0 and args.height == 0:
        config = PreprocessConfig(color_order=args.color_order, grayscale=args.grayscale)
    elif args.width > 0 and args.height > 0:
        config = PreprocessConfig(
            width=args.width,
            height=args.height,
            color_order=args.color_order,
            grayscale=args.grayscale,
        )
    else:
        parser.error("--width and --height must both be 0 or both be positive")

    metrics = Metrics()
    client = FrameClient(args.socket, metrics=metrics)
    preprocessor = Preprocessor(config)
    detector = StateDetector(confidence_threshold=args.confidence_threshold)
    pipeline = ObservationPipeline(client, preprocessor, classifier, detector, metrics)

    start = time.monotonic()
    last_log = start
    seen_changes = 0
    last_sequence: int | None = None
    logger.info("starting pipeline with %s on %s", type(classifier).__name__, args.socket)
    client.start()
    pipeline.start()
    try:
        while True:
            if args.duration is not None and time.monotonic() - start >= args.duration:
                break
            result = pipeline.wait_for_next_result(after_sequence=last_sequence, timeout=0.25)
            if result is not None:
                last_sequence = result.sequence
                if pipeline.change_count > seen_changes:
                    seen_changes = pipeline.change_count
                    change = pipeline.latest_state_change
                    logger.info(
                        "STATE CHANGE %s -> %s (confidence=%s seq=%s timestamp_ns=%s)",
                        change.previous_state,
                        change.new_state,
                        change.confidence,
                        change.sequence,
                        change.timestamp_ns,
                    )
            now = time.monotonic()
            if now - last_log >= args.log_interval:
                last_log = now
                latest = pipeline.latest_result
                logger.info(
                    "state=%s confidence=%s seq=%s connected=%s metrics=%s",
                    latest.state if latest else None,
                    latest.confidence if latest else None,
                    latest.sequence if latest else None,
                    client.connected,
                    metrics.snapshot(),
                )
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        client.close()
        logger.info("final metrics: %s", metrics.snapshot())
        if pipeline.last_error:
            logger.warning("last pipeline error: %s", pipeline.last_error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
