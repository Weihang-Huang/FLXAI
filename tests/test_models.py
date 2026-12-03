from flxai.models import build_model


def test_parameter_counts():
    long = build_model("dnn", 122, 5, variant="long")
    compact = build_model("dnn", 122, 5, variant="short")
    assert long.n_params == 40_933
    assert compact.n_params == 10_117
    assert long.size_bytes == 4 * long.n_params
