"""
Base dataset class for VLTK.

All dataset loaders inherit from BaseDataset and implement
the abstract methods for loading samples.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union, Optional, List, Iterator, Dict, Any

from vltk.data.core import Sample


class BaseDataset(ABC):
    """
    Abstract base class for all VLTK datasets.

    Subclasses must implement:
        - _load_index(): Build list of sample IDs
        - _load_sample(id): Load a single sample

    Attributes:
        NAME: Dataset identifier
        TASKS: Supported tasks (e.g., ['translation', 'recognition'])
        LANGUAGES: Sign languages in dataset (e.g., ['bsl', 'asl'])

    Example:
        >>> class MyDataset(BaseDataset):
        ...     NAME = "mydataset"
        ...     def _load_index(self): ...
        ...     def _load_sample(self, sample_id): ...
        >>>
        >>> dataset = MyDataset("/path/to/data", split="train")
        >>> sample = dataset[0]
    """

    NAME: str = "base"
    TASKS: List[str] = []
    LANGUAGES: List[str] = []
    CITATION: str = ""

    # Default paths (can be overridden)
    DEFAULT_VIDEO_ROOT: Optional[Path] = None
    DEFAULT_FEATURE_ROOT: Optional[Path] = None

    def __init__(
        self,
        root: Union[str, Path],
        split: str = "train",
        feature_root: Optional[Union[str, Path]] = None,
        load_poses: bool = False,
        pose_format: Optional[str] = None,
        fps: float = 25.0,
    ):
        """
        Initialize dataset.

        Args:
            root: Path to dataset root directory
            split: Data split ('train', 'val', 'test')
            feature_root: Optional path to pre-extracted features
            load_poses: Whether to load pose data with each sample
            pose_format: Pose format to load ('wilor', 'smplx', etc.)
            fps: Frames per second for pose data
        """
        self.root = Path(root)
        self.split = split
        self.feature_root = Path(feature_root) if feature_root else self.DEFAULT_FEATURE_ROOT
        self.load_poses = load_poses
        self.pose_format = pose_format
        self.fps = fps

        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        self._index = self._load_index()

    @abstractmethod
    def _load_index(self) -> List[str]:
        """
        Build list of sample IDs for current split.

        Returns:
            List of unique sample identifiers
        """
        ...

    @abstractmethod
    def _load_sample(self, sample_id: str) -> Sample:
        """
        Load a single sample by ID.

        Args:
            sample_id: Unique sample identifier

        Returns:
            Sample instance with available data
        """
        ...

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, idx: int) -> Sample:
        if idx < 0 or idx >= len(self._index):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self)}")
        sample_id = self._index[idx]
        return self._load_sample(sample_id)

    def __iter__(self) -> Iterator[Sample]:
        for idx in range(len(self)):
            yield self[idx]

    def get_by_id(self, sample_id: str) -> Sample:
        """Load sample by ID directly."""
        if sample_id not in self._index:
            raise KeyError(f"Sample ID not found: {sample_id}")
        return self._load_sample(sample_id)

    @property
    def sample_ids(self) -> List[str]:
        """List of all sample IDs."""
        return self._index.copy()

    @property
    def num_samples(self) -> int:
        """Number of samples in dataset."""
        return len(self._index)

    def get_split_ids(self, split: str) -> List[str]:
        """
        Get sample IDs for a specific split.

        Override this method if split filtering is needed.
        """
        if split == self.split:
            return self._index.copy()
        # Would need to reload with different split
        raise NotImplementedError("Changing split requires re-initialization")

    def summary(self) -> Dict[str, Any]:
        """Get dataset summary statistics."""
        return {
            "name": self.NAME,
            "split": self.split,
            "num_samples": len(self),
            "root": str(self.root),
            "feature_root": str(self.feature_root) if self.feature_root else None,
            "tasks": self.TASKS,
            "languages": self.LANGUAGES,
        }

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"name={self.NAME!r}, "
            f"split={self.split!r}, "
            f"num_samples={len(self)})"
        )
