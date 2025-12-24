import pickle
import json
import os
from config import CONFIG


def save_all_artifacts(best_model, best_name, metrics, preprocessor, selector, feature_names):
    path = CONFIG['output_paths']['models']
    with open(os.path.join(path, 'best_model.pkl'), 'wb') as f:
        pickle.dump(best_model, f)
    with open(os.path.join(path, 'preprocessor.pkl'), 'wb') as f:
        pickle.dump(preprocessor, f)
    with open(os.path.join(path, 'selector.pkl'), 'wb') as f:
        pickle.dump(selector, f)

    metadata = {"model": best_name, "features": feature_names, "metrics": metrics}
    with open(os.path.join(path, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=4)
    print("Deployment artifacts successfully saved.")