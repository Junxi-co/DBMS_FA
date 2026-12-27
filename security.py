"""Access control test. Needs MongoDB with authorization enabled.
Set MONGODB_URI to an administrator connection string, then: python security.py
"""
import os, secrets
from pathlib import Path
import pandas as pd
from pymongo import MongoClient
from pymongo.errors import OperationFailure

uri = os.environ["MONGODB_URI"]
host = os.getenv("MONGO_HOST", "127.0.0.1:27017")

def allowed(action):
    try:
        action(); return True
    except OperationFailure as e:
        if e.code != 13:  # 13 means Unauthorized
            raise
        return False

with MongoClient(f"mongodb://{host}") as anon:
    if allowed(lambda: anon.seg2102.detections.find_one()):
        raise SystemExit("Anyone can read the data: enable authorization first.")

rows = [dict(user="no login", operation="read", allowed=False, expected=False)]
with MongoClient(uri) as admin:
    db = admin.seg2102
    if "detections" not in db.list_collection_names():
        raise SystemExit("Run study.py with --mongo first.")
    sample = db.detections.find_one({}, {"_id": 0})
    test_run = "access-test-" + secrets.token_hex(8)
    nothing = {"run": test_run + "-none"}  # matches no document, so real logs are safe
    for role, grant, expected in [
        ("log_reader", ["find"], {"read": True, "insert": False, "delete": False}),
        ("log_writer", ["insert"], {"read": False, "insert": True, "delete": False})]:
        privileges = [{"resource": {"db": "seg2102", "collection": "detections"}, "actions": grant}]
        if db.command("rolesInfo", role)["roles"]:
            db.command("updateRole", role, privileges=privileges, roles=[])
        else:
            db.command("createRole", role, privileges=privileges, roles=[])
        user, password = role + "_user", secrets.token_urlsafe(24)
        if db.command("usersInfo", user)["users"]:
            db.command("dropUser", user)
        db.command("createUser", user, pwd=password, roles=[role])
        try:
            with MongoClient(f"mongodb://{host}", username=user, password=password,
                             authSource="seg2102") as client:
                c = client.seg2102.detections
                for op, action in [
                    ("read", lambda: c.find_one()),
                    ("insert", lambda: c.insert_one(dict(sample, run=test_run))),
                    ("delete", lambda: c.delete_one(nothing))]:
                    rows.append(dict(user=role, operation=op, allowed=allowed(action),
                                     expected=expected[op]))
        finally:
            db.command("dropUser", user)
    db.detections.delete_many({"run": test_run})

table = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
table.to_csv("results/access_control.csv", index=False)
print(table.to_string(index=False))
