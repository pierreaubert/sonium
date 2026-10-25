#!/usr/bin/env python3
"""Summarize genuine BSR format experiments and conversion amortization."""
import argparse
import json
import math
import pathlib
from p5_summarize import summarize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('files', nargs='+', type=pathlib.Path)
args = parser.parse_args()
rows = []
for path in args.files:
    source = json.loads(path.read_text())
    row = summarize(source['samples'])
    saving = row['baseline_median_ms'] - row['candidate_median_ms']
    row.update({key: source[key] for key in [
        'task_id', 'fixture_hash', 'dtype', 'n', 'padded_n', 'padded_rows',
        'block_size', 'csr_nnz', 'bsr_stored_blocks', 'bsr_stored_scalar_slots',
        'bsr_padded_zero_slots', 'csr_index_bytes', 'bsr_index_bytes',
        'csr_payload_bytes', 'bsr_payload_bytes', 'csr_allocation_bytes',
        'bsr_allocation_bytes', 'padding_ms', 'conversion_ms', 'total_prepare_ms',
        'conversion_peak_matrix_payload_bytes', 'cpu_csr_kernel',
        'bandwidth_threads', 'bandwidth_threads_for_nnz', 'compute_threads',
        'partial_tail_checked_rejection', 'cuda_native_bsr']})
    row.update({'break_even_apply_count': math.ceil(source['total_prepare_ms'] / saving) if saving > 0 else None,
                'operation': 'existing public host CSR apply_into versus BsrMatrix<f64,4> apply_into',
                'raw_samples': str(path), 'max_error': max(x['max_error'] for x in source['samples']),
                'automatic_dispatch_promoted': False})
    rows.append(row)
print(json.dumps({'schema': 'sonium.cuda2.p5-bsr/v1', 'rows': rows}, indent=2))
