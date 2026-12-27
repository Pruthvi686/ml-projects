# Incremental ETL pipeline

Loads only the rows that changed since the last run, instead of reloading everything.

```bash
pip install -r requirements.txt
python benchmark.py
```

1. **Extract** rows with `updated_at` above the saved watermark.
2. **Validate** them. Bad rows go to a quarantine file with the reason.
3. **Upsert** good rows into Parquet files partitioned by day.
4. **Move the watermark last.** After a crash the batch is read again, and the upsert makes that safe.

## Result

500,000 existing orders, then one day with 5,000 new and 500 changed orders:

| Run | Rows read | Time |
|---|---|---|
| Full reload | 505,000 | 1.99 s |
| Incremental | 5,500 | 0.17 s |

The benchmark also checks that both approaches produce exactly the same table. Timings vary by machine.

## The tradeoff

A full reload is simple and always starts clean. Incremental loading is faster but needs more care:

- Deleted source rows are not detected.
- A row saved late with an old `updated_at` would be missed.
- An order's date must not change, because it decides the partition.

An occasional full reload covers all three. `dag.py` schedules the pipeline with Airflow 2.x; it is not covered by the tests.
