## Cosa cambia e perché

## Come l'ho verificato
<!-- comandi realmente eseguiti e risultato -->

## Checklist
- [ ] `uv run pytest -n auto` e `uv run ruff check .` passano
- [ ] Nessuna modifica al contratto (`docs/INTERFACES.md`, `configs/schema.yaml`), oppure concordata con il collega
- [ ] Nessuna feature usa dati successivi all'istante t
- [ ] Nessun dataset o checkpoint pesante nel commit
- [ ] `docs/STATUS.md` aggiornato (e `docs/DECISIONS.md` se ho preso una decisione)
