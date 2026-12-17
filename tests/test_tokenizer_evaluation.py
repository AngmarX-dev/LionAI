from lionai.data.tokenizer_evaluation import _length_report, _percentile


def test_percentile_and_context_overflow():
    assert _percentile([1, 2, 3, 4, 5], 0.50) == 3
    report = _length_report([100, 500, 900], (512, 1024))
    assert report["p50"] == 500
    assert report["context_overflow"]["512"]["count"] == 1
    assert report["context_overflow"]["1024"]["rate"] == 0
