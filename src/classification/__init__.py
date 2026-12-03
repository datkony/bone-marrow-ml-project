"""Phân loại Hồi quy Logistic và MLP theo Proposal_hoan_thien_ke_hoach_va_phan_cong3.md §5.3, §6.

Import các module để `ClassificationStep` được đăng ký khi giai đoạn classification chạy.
"""

from src.classification.data import build_splits, encode_labels, load_assignments  # noqa: F401
from src.classification.models import fit_model, grid, make_model, metrics_detail  # noqa: F401
from src.classification.representations import RepresentationBuilder  # noqa: F401
from src.classification.step import ClassificationStep  # noqa: F401
