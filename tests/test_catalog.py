"""GPU strength grades in the catalog."""



def test_gpus_are_graded_by_strength():
    from colab_bridge.catalog.catalog import default_catalog

    cat = default_catalog()
    grades = {cat.gpus[k].key_for(v): v.grade for k in cat.gpus for v in cat.gpus[k].variants}
    assert grades == {"T4": 1, "L4": 2, "A100-40": 3, "A100-80": 4, "G4": 4, "H100": 5}
    assert cat.gpu("L4").grade_label == "Standard" and cat.gpu("A100").grade_label == "Strong"
    assert cat.gpu("A100").variant_for("NVIDIA A100-SXM4-80GB").grade_label == "Very strong"
    assert cat.gpu("H100").grade_label == "Maximum" and cat.gpu("T4").grade_label == "Basic"


def test_model_lookup_ignores_case_and_latest():
    from colab_bridge.catalog.catalog import default_catalog

    cat = default_catalog()
    tag = next(m.tag for m in cat.models if ":" in m.tag)
    assert cat.model(tag.upper()) is cat.model(tag)
    assert cat.model(f"  {tag} ") is cat.model(tag)
