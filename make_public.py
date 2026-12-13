import sys
from huggingface_hub import HfApi, whoami

REPOS = [
    ('model', 'Eldar21/az-qwen7b-gguf'),
    ('model', 'Eldar21/az-qwen7b-adapter'),
    ('model', 'Eldar21/az-qwen7b-ckpt'),
    ('dataset', 'Eldar21/az-sft-v1'),
    ('model', 'Eldar21/az-qwen7b-v2-gguf'),
    ('model', 'Eldar21/az-qwen7b-v2-adapter'),
    ('model', 'Eldar21/az-qwen7b-v2-ckpt'),
]

token = input('HF token (yapışdır, Enter): ').strip()
print('Token uzunluğu:', len(token), '| başlanğıc:', (token[:4] + '...') if token else '(boş)')

try:
    user = whoami(token=token)
    print('Hesab:', user['name'])
except Exception as e:
    print('Token yoxlanmadı:', e)
    print('Yeni Write token yarat: https://huggingface.co/settings/tokens')
    sys.exit(1)

api = HfApi(token=token)

for repo_type, repo in REPOS:
    api.update_repo_settings(repo_id=repo, private=False, repo_type=repo_type)
    prefix = 'datasets/' if repo_type == 'dataset' else ''
    print('Public:', f'https://huggingface.co/{prefix}{repo}')

print('Hazırdır.')
