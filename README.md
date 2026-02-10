# Transformer (arXiv:1706.03762)

Implementação em PyTorch do paper **"Attention Is All You Need"**.

## O que está implementado

- Encoder-decoder Transformer completo
- Scaled dot-product attention + multi-head attention
- Positional encoding senoidal
- Máscaras de padding e causal (look-ahead)
- Feed-forward position-wise
- Label smoothing
- Scheduler Noam (warmup + decaimento)
- Decodificação greedy
- Script de treino em tarefa sintética de cópia

## Estrutura

- `transformer_paper/model.py`: arquitetura do Transformer
- `transformer_paper/training.py`: máscaras, loss, scheduler e utilitários
- `scripts/train_copy_task.py`: treino de ponta a ponta em copy task
- `tests/test_transformer.py`: smoke tests de forma e máscara causal

## Instalação

```bash
python -m pip install -r requirements.txt
```

## Rodando testes

```bash
python -m unittest discover -s tests -p "test_*.py"
```

## Treino de validação (copy task)

```bash
python scripts/train_copy_task.py --steps 1500 --batch-size 64 --seq-len 10
```

Exemplo rápido:

```bash
python scripts/train_copy_task.py --steps 300 --batch-size 32 --seq-len 8 --d-model 64 --layers 2
```

## Observações sobre fidelidade ao paper

- Defaults de arquitetura seguem o paper (N=6, d_model=512, d_ff=2048, h=8, dropout=0.1) via `TransformerConfig`.
- Otimizador recomendado no paper está reproduzido: Adam (`betas=(0.9, 0.98)`, `eps=1e-9`) + Noam schedule.
- Label smoothing padrão de `0.1`.
