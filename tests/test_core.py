import numpy as np
import pandas as pd
from neuronchat.core import InteractionEntry, NeuronChat


def test_interaction_entry_creation():
    entry = InteractionEntry(
        lig_contributor=["CHAT", "SLC18A3"],
        receptor_subunit=["CHRM1"],
        lig_contributor_group=[1, 2],
        lig_contributor_coeff=[1.0, 1.0],
        receptor_subunit_group=[1],
        receptor_subunit_coeff=[1.0],
        interaction_type="neural",
        ligand_type="neurotransmitter",
    )
    assert entry.lig_contributor == ["CHAT", "SLC18A3"]
    assert entry.receptor_subunit_coeff == [1.0]


def test_neuronchat_creation_minimal():
    data = np.random.rand(5, 10)
    data_sig = pd.DataFrame(
        np.random.rand(10, 3),
        columns=["gene1", "gene2", "gene3"],
    )
    data_sig["cell_subclass"] = ["A"] * 5 + ["B"] * 5
    meta = pd.DataFrame(index=[f"cell_{i}" for i in range(10)])
    idents = pd.Categorical(["A"] * 5 + ["B"] * 5)
    db = {}
    lr = []

    obj = NeuronChat(
        data=data,
        data_signaling=data_sig,
        meta=meta,
        idents=idents,
        db=db,
        lr=lr,
    )
    assert obj.net is None
    assert obj.mode == "single"


def test_neuronchat_optional_fields_default_none():
    data = np.zeros((2, 4))
    data_sig = pd.DataFrame({"g1": [0.1, 0.2, 0.3, 0.4], "cell_subclass": ["A", "A", "B", "B"]})
    obj = NeuronChat(
        data=data,
        data_signaling=data_sig,
        meta=pd.DataFrame(),
        idents=pd.Categorical(["A", "A", "B", "B"]),
        db={},
        lr=[],
    )
    assert obj.net is None
    assert obj.net0 is None
    assert obj.pvalue is None
    assert obj.fc is None
    assert obj.info is None
    assert obj.ligand_abundance is None
    assert obj.target_abundance is None
