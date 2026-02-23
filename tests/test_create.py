import anndata
import numpy as np
import pandas as pd
import pytest
import scipy.sparse
from neuronchat.core import NeuronChat
from neuronchat.create import create_neuronchat


@pytest.fixture
def mock_adata():
    """AnnData with 20 cells, 10 genes. Some genes match mouse DB entries."""
    np.random.seed(42)
    n_cells, n_genes = 20, 10
    gene_names = ["Vip", "Vipr1", "Npy", "Npy1r", "Gls", "Slc17a6",
                   "FakeGene1", "FakeGene2", "FakeGene3", "FakeGene4"]
    cell_names = [f"cell_{i}" for i in range(n_cells)]
    X = np.random.rand(n_cells, n_genes)
    obs = pd.DataFrame(
        {"cell_type": (["Exc"] * 10 + ["Inh"] * 10)},
        index=cell_names,
    )
    var = pd.DataFrame(index=gene_names)
    return anndata.AnnData(X=X, obs=obs, var=var)


class TestCreateNeuronChat:
    def test_returns_neuronchat(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        assert isinstance(obj, NeuronChat)

    def test_signaling_genes_filtered(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        sig_cols = [c for c in obj.data_signaling.columns if c != "cell_subclass"]
        for gene in sig_cols:
            assert gene in mock_adata.var_names

    def test_normalized_to_01(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        sig_cols = [c for c in obj.data_signaling.columns if c != "cell_subclass"]
        values = obj.data_signaling[sig_cols].values
        assert values.max() <= 1.0 + 1e-15
        assert values.min() >= 0.0

    def test_cell_subclass_column(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        assert "cell_subclass" in obj.data_signaling.columns
        assert set(obj.data_signaling["cell_subclass"]) == {"Exc", "Inh"}

    def test_db_sorted_and_deduped(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        names = list(obj.db.keys())
        assert names == sorted(names)

    def test_lr_matches_db_keys(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        assert obj.lr == list(obj.db.keys())

    def test_idents_set(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        assert len(obj.idents) == 20

    def test_mode_is_single(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        assert obj.mode == "single"

    def test_layer_parameter(self, mock_adata):
        mock_adata.layers["normalized"] = mock_adata.X * 2
        obj = create_neuronchat(
            mock_adata, db="mouse", group_by="cell_type", layer="normalized"
        )
        sig_cols = [c for c in obj.data_signaling.columns if c != "cell_subclass"]
        values = obj.data_signaling[sig_cols].values
        assert values.max() <= 1.0 + 1e-15

    def test_sparse_matrix_input(self, mock_adata):
        """create_neuronchat should handle sparse matrix input identically."""
        dense_obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        mock_adata.X = scipy.sparse.csr_matrix(mock_adata.X)
        sparse_obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        sig_cols = [c for c in dense_obj.data_signaling.columns if c != "cell_subclass"]
        np.testing.assert_array_almost_equal(
            dense_obj.data_signaling[sig_cols].values,
            sparse_obj.data_signaling[sig_cols].values,
        )

    def test_custom_db_dict(self, mock_adata):
        from neuronchat.core import InteractionEntry
        custom_db = {
            "test_pair": InteractionEntry(
                lig_contributor=["Vip"],
                receptor_subunit=["Vipr1"],
                lig_contributor_group=[1],
                lig_contributor_coeff=[1.0],
                receptor_subunit_group=[1],
                receptor_subunit_coeff=[1.0],
                interaction_type="custom",
                ligand_type="custom",
            )
        }
        obj = create_neuronchat(mock_adata, db=custom_db, group_by="cell_type")
        assert "test_pair" in obj.db

    def test_keep_data_true_stores_matrix(self, mock_adata):
        obj = create_neuronchat(mock_adata, db="mouse", group_by="cell_type")
        assert obj.data is not None
        assert obj.data.shape[0] == 20

    def test_keep_data_false_no_matrix(self, mock_adata):
        obj = create_neuronchat(
            mock_adata, db="mouse", group_by="cell_type", keep_data=False
        )
        assert obj.data is None

    def test_no_signaling_gene_overlap_raises(self):
        """Custom DB with no matching genes should raise ValueError."""
        from neuronchat.core import InteractionEntry
        adata = anndata.AnnData(
            X=np.random.rand(5, 3),
            obs=pd.DataFrame({"cell_type": ["A"] * 5}, index=[f"c{i}" for i in range(5)]),
            var=pd.DataFrame(index=["GeneX", "GeneY", "GeneZ"]),
        )
        custom_db = {
            "pair1": InteractionEntry(
                lig_contributor=["NoMatch1"],
                receptor_subunit=["NoMatch2"],
                lig_contributor_group=[1],
                lig_contributor_coeff=[1.0],
                receptor_subunit_group=[1],
                receptor_subunit_coeff=[1.0],
                interaction_type="test",
                ligand_type="test",
            )
        }
        with pytest.raises(ValueError, match="No signaling genes"):
            create_neuronchat(adata, db=custom_db, group_by="cell_type")
