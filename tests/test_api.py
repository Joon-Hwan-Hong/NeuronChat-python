def test_public_api_imports():
    from neuronchat import (
        NeuronChat,
        InteractionEntry,
        create_neuronchat,
        merge_neuronchat,
        run_neuronchat,
        net_aggregation,
        update_interaction_db,
        load_db,
        get_backend,
    )
    assert NeuronChat is not None
    assert create_neuronchat is not None
