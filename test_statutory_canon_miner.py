from statutory_canon_miner import build_reference_opinion_corpus, evaluate_corpus


def test_canon_polarity_and_cohens_kappa():
    scores, diag = evaluate_corpus(build_reference_opinion_corpus())
    by_id = {s.opinion_id: s for s in scores}

    assert by_id["CA7-STAT-01"].net_textualism_index > 0.5
    assert by_id["CA7-STAT-01"].predicted_methodology == "TEXTUALIST"
    assert by_id["CA2-STAT-05"].net_textualism_index < -0.5
    assert by_id["CA2-STAT-05"].predicted_methodology == "PURPOSIVIST"
    assert diag["Cohens_Kappa_Human_vs_CanonLexicon"] >= 0.85
