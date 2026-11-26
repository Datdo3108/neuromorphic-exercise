"""Build the new three-date periodic LIF input without mixing PA conditions."""
import numpy as np
import train_bacteria_lif_new_batches as batch

OUT = batch.ROOT / 'analysis/bacteria_lif_mediator_20261106_v1'

if __name__ == '__main__':
    OUT.mkdir(parents=True)
    batch.OUT = OUT
    batch.SOURCES = [
        batch.DATA / '2026-10-22/spiking firing',
        batch.DATA / '2026-10-29/spike firing',
        batch.DATA / '2026-11-05/Spike firing',
    ]
    rows = batch.new_segments(
        extra_aliases={'ec':'E. coli', 'e coli':'E. coli',
                       'mutan':'MP-deficient mutant', 'pa+mediator':'PA+mediator'},
        exclude=lambda root, path: root.parent.name == '2026-11-05'
        and path.relative_to(root).parts[0].lower() == 'pa',
    )
    rows.drop(columns='role').to_csv(OUT/'segment_manifest.csv', index=False)
    counts = rows.groupby(['batch','label']).agg(
        files=('file','nunique'), segments=('file','size'))
    counts.to_csv(OUT/'sample_counts.csv')
    print(counts.to_string(), flush=True)
    batch.encoder.numeric_trace = batch.read_trace
    events, context, qc = batch.encoder.event_rasters(rows)
    qc.to_csv(OUT/'encoding_qc.csv', index=False)
    np.savez_compressed(OUT/'encoded_inputs.npz', events=events, context=context)
    print(events.shape, context.shape, flush=True)
