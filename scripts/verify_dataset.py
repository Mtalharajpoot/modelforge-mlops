import sys, yaml

expected = yaml.safe_load(open(sys.argv[1]))
actual = yaml.safe_load(open("configs/config.yaml"))
e = expected["dataset_fingerprint_sha256"]
a = actual["dataset_fingerprint_sha256"]
print("expected:", e)
print("rebuilt :", a)
if e != a:
    sys.exit("DATASET MISMATCH: rebuilt dataset differs from the champion's training data")
print("Dataset fingerprint matches")