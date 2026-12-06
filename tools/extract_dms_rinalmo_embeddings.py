#!/usr/bin/env python3
import sys
from pathlib import Path

import extract_rinalmo_embeddings as extractor


extractor.JSONL_DIR = "/teams/HoulabData_1788502323/liucunyu/foldnar/shape_audit_20261207"
extractor.OUT_DIR = "/teams/HoulabData_1788502323/liucunyu/foldnar/shape_audit_20261207/embeddings"
sys.argv = [sys.argv[0], "--split", "dms_pdb_panel", "--batch-size", "2", "--device", "cuda"]
raise SystemExit(extractor.main())
