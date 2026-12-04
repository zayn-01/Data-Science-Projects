from contextlib import contextmanager
import warnings


@contextmanager
def econml_lightgbm_array_compat():
    # EconML uses positional arrays; the shared encoder keeps their order stable.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=(
                r"X does not have valid feature names, but LGBM"
                r"(?:Classifier|Regressor) was fitted with feature names"
            ),
            category=UserWarning,
            module=r"sklearn\.utils\.validation",
        )
        yield
