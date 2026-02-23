from datasets import load_dataset

datasets_to_load = {
    'ravdess': 'narad/ravdess',
    'crema-d': 'garret361/crema-d',
    'tess': 'AbstractTTS/TESS',
    'savee': 'AbstractTTS/SAVEE',
    'emodb': 'renumics/emodb'
}

for name, path in datasets_to_load.items():
    print(f"\n--- Checking {name} ({path}) ---")
    try:
        ds = load_dataset(path, split='train')
        item = ds[0]
        print(f"Keys: {list(item.keys())}")
        print(f"Features: {ds.features}")
    except Exception as e:
        print(f"Error checking {name}: {e}")
