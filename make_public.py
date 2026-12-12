import getpass
from huggingface_hub import HfApi

REPOS = [
    ('model', 'Eldar21/az-qwen7b-gguf'),
    ('model', 'Eldar21/az-qwen7b-adapter'),
    ('model', 'Eldar21/az-qwen7b-ckpt'),
    ('dataset', 'Eldar21/az-sft-v1'),
]

token = getpass.getpass('HF token (Write): ')
api = HfApi(token=token)

for repo_type, repo in REPOS:
    api.update_repo_settings(repo_id=repo, private=False, repo_type=repo_type)
    print('Public:', f'https://huggingface.co/{repo}')

print('Hazırdır.')
