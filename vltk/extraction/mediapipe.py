"""
MediaPipe pose extraction wrapper.

MediaPipe provides 33 body keypoints, 21 hand keypoints per hand,
and 468 face landmarks. This wrapper provides a unified interface
for extracting these poses from videos.

Usage:
    from vltk.extraction.mediapipe import MediaPipeExtractor

    extractor = MediaPipeExtractor()
    extractor.load_model()
    result = extractor.extract_from_video("video.mp4")

    # Access poses
    body_poses = result.poses  # PoseSequence with body keypoints
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Dict, Any, Union, List
import numpy as np

from vltk.data.core import PoseSequence
from vltk.extraction.base import (
    PoseExtractor,
    ExtractionConfig,
    ExtractionResult,
    get_video_info,
    read_video_frames,
)


@dataclass
class MediaPipeConfig(ExtractionConfig):
    """MediaPipe-specific configuration."""
    # Detection components to enable
    enable_body: bool = True
    enable_hands: bool = True
    enable_face: bool = False

    # Model complexity (0, 1, 2)
    model_complexity: int = 1

    # Detection confidence
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Static image mode (disable tracking)
    static_image_mode: bool = False


class MediaPipeExtractor(PoseExtractor):
    """
    MediaPipe pose extractor.

    Extracts body pose (33 keypoints), hand landmarks (21 per hand),
    and optionally face landmarks (468 points).
    """

    def __init__(self, config: Optional[MediaPipeConfig] = None):
        super().__init__(config or MediaPipeConfig())
        self.config: MediaPipeConfig = self.config
        self._holistic = None
        self._hands = None
        self._pose = None

    @property
    def name(self) -> str:
        return "mediapipe"

    @property
    def output_format(self) -> str:
        return "mediapipe"

    def load_model(self, **kwargs) -> None:
        """Load MediaPipe models."""
        try:
            import mediapipe as mp
        except ImportError:
            raise ImportError(
                "mediapipe required: pip install mediapipe"
            )

        self._mp = mp

        if self.config.enable_body and self.config.enable_hands:
            # Use holistic for combined detection
            self._holistic = mp.solutions.holistic.Holistic(
                static_image_mode=self.config.static_image_mode,
                model_complexity=self.config.model_complexity,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
        elif self.config.enable_body:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=self.config.static_image_mode,
                model_complexity=self.config.model_complexity,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )
        elif self.config.enable_hands:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=self.config.static_image_mode,
                max_num_hands=2,
                model_complexity=self.config.model_complexity,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
            )

        self._initialized = True

    def _process_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Process a single frame."""
        result = {
            "body": None,
            "left_hand": None,
            "right_hand": None,
            "face": None,
        }

        if self._holistic is not None:
            detection = self._holistic.process(frame)

            if detection.pose_landmarks:
                result["body"] = self._landmarks_to_array(
                    detection.pose_landmarks.landmark, 33
                )

            if detection.left_hand_landmarks:
                result["left_hand"] = self._landmarks_to_array(
                    detection.left_hand_landmarks.landmark, 21
                )

            if detection.right_hand_landmarks:
                result["right_hand"] = self._landmarks_to_array(
                    detection.right_hand_landmarks.landmark, 21
                )

            if self.config.enable_face and detection.face_landmarks:
                result["face"] = self._landmarks_to_array(
                    detection.face_landmarks.landmark, 468
                )

        elif self._pose is not None:
            detection = self._pose.process(frame)
            if detection.pose_landmarks:
                result["body"] = self._landmarks_to_array(
                    detection.pose_landmarks.landmark, 33
                )

        elif self._hands is not None:
            detection = self._hands.process(frame)
            if detection.multi_hand_landmarks:
                for hand_landmarks, handedness in zip(
                    detection.multi_hand_landmarks,
                    detection.multi_handedness
                ):
                    hand_type = handedness.classification[0].label.lower()
                    key = f"{hand_type}_hand"
                    result[key] = self._landmarks_to_array(
                        hand_landmarks.landmark, 21
                    )

        return result

    def _landmarks_to_array(
        self, landmarks, num_landmarks: int
    ) -> np.ndarray:
        """Convert MediaPipe landmarks to numpy array."""
        arr = np.zeros((num_landmarks, 4), dtype=np.float32)

        for i, lm in enumerate(landmarks):
            if i >= num_landmarks:
                break
            arr[i] = [lm.x, lm.y, lm.z, lm.visibility if hasattr(lm, 'visibility') else 1.0]

        return arr

    def extract_from_video(
        self,
        video_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
    ) -> ExtractionResult:
        """Extract poses from video."""
        if not self._initialized:
            self.load_model()

        video_path = Path(video_path)
        info = get_video_info(video_path)
        fps = info["fps"]
        num_frames = info["num_frames"]

        # Read and process frames
        frames = read_video_frames(video_path)
        result = self.extract_from_frames(frames, fps=fps)
        result.metadata["source_video"] = str(video_path)
        result.metadata["video_info"] = info

        # Save if output path provided
        if output_path is not None:
            self.save_results(result, output_path)

        return result

    def extract_from_frames(
        self,
        frames: np.ndarray,
        fps: float = 25.0,
    ) -> ExtractionResult:
        """Extract poses from numpy frames."""
        if not self._initialized:
            self.load_model()

        num_frames = len(frames)

        # Initialize storage
        body_data = []
        left_hand_data = []
        right_hand_data = []
        body_conf = []
        left_hand_conf = []
        right_hand_conf = []

        for i, frame in enumerate(frames):
            if self.config.verbose and i % 100 == 0:
                print(f"  Frame {i}/{num_frames}")

            detection = self._process_frame(frame)

            # Body
            if detection["body"] is not None:
                body_data.append(detection["body"][:, :3])
                body_conf.append(detection["body"][:, 3])
            else:
                body_data.append(np.zeros((33, 3), dtype=np.float32))
                body_conf.append(np.zeros(33, dtype=np.float32))

            # Left hand
            if detection["left_hand"] is not None:
                left_hand_data.append(detection["left_hand"][:, :3])
                left_hand_conf.append(detection["left_hand"][:, 3])
            else:
                left_hand_data.append(np.zeros((21, 3), dtype=np.float32))
                left_hand_conf.append(np.zeros(21, dtype=np.float32))

            # Right hand
            if detection["right_hand"] is not None:
                right_hand_data.append(detection["right_hand"][:, :3])
                right_hand_conf.append(detection["right_hand"][:, 3])
            else:
                right_hand_data.append(np.zeros((21, 3), dtype=np.float32))
                right_hand_conf.append(np.zeros(21, dtype=np.float32))

        # Convert to arrays
        body_data = np.array(body_data, dtype=np.float32)
        left_hand_data = np.array(left_hand_data, dtype=np.float32)
        right_hand_data = np.array(right_hand_data, dtype=np.float32)

        # Combine body and hands (total: 33 + 21 + 21 = 75 keypoints)
        combined_data = np.concatenate(
            [body_data, left_hand_data, right_hand_data], axis=1
        )
        combined_conf = np.concatenate(
            [np.array(body_conf), np.array(left_hand_conf), np.array(right_hand_conf)],
            axis=1
        )

        # Create PoseSequence
        poses = PoseSequence(
            data=combined_data,
            fps=fps,
            format="mediapipe",
            confidence=combined_conf,
            metadata={
                "num_body_keypoints": 33,
                "num_hand_keypoints": 21,
                "keypoint_order": ["body", "left_hand", "right_hand"],
                "extractor": self.name,
            }
        )

        return ExtractionResult(
            poses=poses,
            num_frames=num_frames,
            num_detections=num_frames,  # One detection per frame
            fps=fps,
            metadata=poses.metadata,
        )

    def close(self):
        """Release resources."""
        if self._holistic is not None:
            self._holistic.close()
        if self._pose is not None:
            self._pose.close()
        if self._hands is not None:
            self._hands.close()
        self._initialized = False


# Convenience function
def extract_mediapipe(
    video_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    enable_hands: bool = True,
    enable_face: bool = False,
) -> ExtractionResult:
    """
    Quick extraction using MediaPipe.

    Args:
        video_path: Input video path
        output_path: Optional output H5 path
        enable_hands: Whether to extract hand landmarks
        enable_face: Whether to extract face landmarks

    Returns:
        ExtractionResult with poses
    """
    config = MediaPipeConfig(
        enable_hands=enable_hands,
        enable_face=enable_face,
    )
    extractor = MediaPipeExtractor(config)
    try:
        return extractor.extract_from_video(video_path, output_path)
    finally:
        extractor.close()
