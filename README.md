# Detecting Obfuscated SQL Injection Attacks Using Machine Learning with MongoDB-Based Attack Logging

Dataset: Modified_SQL_Dataset.csv (columns Query, Label) from
https://www.kaggle.com/datasets/sajid576/sql-injection-dataset (check its licence before sharing).

Place `Modified_SQL_Dataset.csv` in this folder. It is not included in the repository.

## Files
- `study.py`: cleaning, disguises, training, evaluation and MongoDB tests
- `plot.py`: charts
- `security.py`: access control test
- `test_study.py`: unit tests for the normalisers
- `results/`: outputs used in the report

## Run
MongoDB must be running locally for `--mongo`.

    python -m pip install -r requirements.txt
    python -m unittest
    python study.py Modified_SQL_Dataset.csv --mongo
    python plot.py

Running the scripts overwrites the files in results/. Drop --mongo to run without a database.

## Access control (run after study.py)
1. In mongosh, create an administrator:
   db.getSiblingDB("admin").createUser({user:"admin", pwd:passwordPrompt(), roles:["root"]})
2. Add to mongod.conf, then restart MongoDB:
       security:
         authorization: enabled
3. Set MONGODB_URI to mongodb://admin:PASSWORD@127.0.0.1:27017/?authSource=admin
   (percent-encode special characters). Never commit it.
4. python security.py

## Method and limits
- Five stratified group folds, seed 42. Queries identical after recursive normalisation stay on
  the same side. Threshold 0.5. Results are the mean (and standard deviation) over folds.
- Pipelines: `raw`, `normalised` (baseline, one URL decode), `improved` (up to five decodes).
- `split_keyword` and `exec_comment` are not reversed by either normaliser.
- The hard benign set is 40 hand-written inputs, so treat its false positive rate as indicative.
- Disguises are applied to every test row and are not checked to run as valid SQL.
- Query timing and MongoDB logging use the first fold only.
- Logging tests use a single local server and one client. Scalability uses synthetic copies.
- The database stores a hash of each query, not its text. A hash is not anonymisation.

## Outputs
`study.py` rewrites the classifier results; with `--mongo` it also rewrites the database results.
`plot.py` redraws the charts and `security.py` rewrites the access control results.
Report only numbers from your own run.
