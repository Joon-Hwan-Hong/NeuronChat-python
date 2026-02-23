import pytest
from neuronchat.core import InteractionEntry
from neuronchat.database import load_db, update_interaction_db


class TestLoadDb:
    def test_load_mouse(self):
        db = load_db("mouse")
        assert isinstance(db, dict)
        assert len(db) == 183
        assert "Vip_Vipr1" in db
        entry = db["Vip_Vipr1"]
        assert isinstance(entry, InteractionEntry)
        assert entry.lig_contributor == ["Vip"]
        assert entry.receptor_subunit == ["Vipr1"]

    def test_load_human(self):
        db = load_db("human")
        assert isinstance(db, dict)
        assert len(db) == 190

    def test_load_invalid_species(self):
        with pytest.raises(ValueError, match="Unknown database"):
            load_db("zebrafish")

    def test_db_sorted_by_name(self):
        db = load_db("mouse")
        names = list(db.keys())
        assert names == sorted(names)

    def test_multi_gene_entry(self):
        db = load_db("mouse")
        entry = db["Glu_Grin1"]
        assert entry.lig_contributor == ["Gls", "Slc17a6", "Slc17a7", "Slc17a8"]
        assert entry.lig_contributor_group == [1, 2, 2, 2]
        assert entry.lig_contributor_coeff == [1.0, 1.0]


class TestUpdateInteractionDb:
    def test_add_new_entry(self):
        db = {"existing": InteractionEntry(
            lig_contributor=["A"], receptor_subunit=["B"],
            lig_contributor_group=[1], lig_contributor_coeff=[1.0],
            receptor_subunit_group=[1], receptor_subunit_coeff=[1.0],
            interaction_type="test", ligand_type="test",
        )}
        updated = update_interaction_db(
            db,
            interaction_name="new_entry",
            lig_contributor=["C", "D"],
            receptor_subunit=["E"],
        )
        assert "new_entry" in updated
        assert len(updated) == 2
        entry = updated["new_entry"]
        assert entry.lig_contributor == ["C", "D"]
        assert entry.lig_contributor_group == [1, 1]
        assert entry.lig_contributor_coeff == [1.0]

    def test_duplicate_name_raises(self):
        db = {"existing": InteractionEntry(
            lig_contributor=["A"], receptor_subunit=["B"],
            lig_contributor_group=[1], lig_contributor_coeff=[1.0],
            receptor_subunit_group=[1], receptor_subunit_coeff=[1.0],
            interaction_type="test", ligand_type="test",
        )}
        with pytest.raises(ValueError, match="already exists"):
            update_interaction_db(db, "existing", ["X"], ["Y"])

    def test_group_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="doesn't match"):
            update_interaction_db(
                {},
                "bad",
                lig_contributor=["A", "B"],
                receptor_subunit=["C"],
                lig_contributor_group=[1],
                lig_contributor_coeff=[1.0],
            )

    def test_coeff_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="doesn't match"):
            update_interaction_db(
                {},
                "bad",
                lig_contributor=["A", "B"],
                receptor_subunit=["C"],
                lig_contributor_group=[1, 2],
                lig_contributor_coeff=[1.0, 2.0, 3.0],
            )

    def test_custom_groups_and_coeffs(self):
        updated = update_interaction_db(
            {},
            "custom",
            lig_contributor=["A", "B", "C"],
            receptor_subunit=["D"],
            lig_contributor_group=[1, 1, 2],
            lig_contributor_coeff=[2.0, 1.0],
        )
        entry = updated["custom"]
        assert entry.lig_contributor_group == [1, 1, 2]
        assert entry.lig_contributor_coeff == [2.0, 1.0]
        assert entry.interaction_type == "user_defined"
