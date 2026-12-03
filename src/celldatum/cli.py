"""Command line count realization, calibration audits and the certify gate."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from .realize import realize_counts
from .audit import audit_predictions, check_family_overlap
from .h5ad import load_table, dense, _finite_number


def _load(path, layer=None):
    """Matrix from .h5ad (optional layer), .npz (counts key) or .npy."""
    table = load_table(path, layer)
    return dense(table.x)


def _is_h5ad(*paths):
    return any(str(p).endswith('.h5ad') for p in paths)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='celldatum', description='Exact counts, calibration and certification for perturbation predictions')
    sub = parser.add_subparsers(dest='command', required=True)
    realize = sub.add_parser('realize', help='Compile control counts and mean log predictions')
    realize.add_argument('control')
    realize.add_argument('prediction')
    realize.add_argument('output')
    realize.add_argument('-c', action='store_true', help='Prediction contains CPM rather than mean log values')
    realize.add_argument('-s', type=float, default=1e4, help='Library normalization scale')
    realize.add_argument('--obs-key', '--pert-key', dest='pert_key', default='perturbation', help='obs column that names each perturbation block (.h5ad)')
    realize.add_argument('--control-label', '--ctrl-label', dest='ctrl_label', default='control', help='obs value that marks control cells (.h5ad)')
    realize.add_argument('--layer', help='Count layer of the control .h5ad (alias of --ctrl-layer)')
    realize.add_argument('--ctrl-layer', help='Control .h5ad layer; overrides the default X')
    realize.add_argument('--pred-layer', help='Prediction .h5ad layer (default: X)')
    realize.add_argument('--preserve-cell-structure', action='store_true',
                         help='Rank couple per cell predictions to keep cell level structure')
    realize.add_argument('--clip-outliers', action='store_true',
                         help='Explicitly clip aggregate log1p gene means (.h5ad)')
    realize.add_argument('--template-cells', type=int, default=None, metavar='N',
                         help='Draw N control cells without replacement as the template (.h5ad; default: all)')
    realize.add_argument('--template-seed', type=int, default=0, metavar='S',
                         help='Seed of the template draw (default 0)')
    realize.add_argument('--allow-gene-intersection', action='store_true', help='Project onto shared genes with recorded mass/denominator metadata')
    audit = sub.add_parser('audit', help='Audit count predictions against reference cells')
    audit.add_argument('prediction')
    audit.add_argument('reference')
    audit.add_argument('output')
    audit.add_argument('-c', dest='control', help='Control count matrix')
    audit.add_argument('-n', dest='null', action='store_true', help='Evaluate an all-null hypothesis')
    audit.add_argument('-s', type=float, default=1e4)
    overlap = sub.add_parser('check-overlap', help='Inspect transitive HGNC family overlap')
    overlap.add_argument('train')
    overlap.add_argument('test')
    overlap.add_argument('families')
    overlap.add_argument('-o', dest='output')
    cert = sub.add_parser('certify', help='Five gate certification of a predicted .h5ad against control cells')
    cert.add_argument('prediction')
    cert.add_argument('--ctrl', required=True, help='Control cells (.h5ad, .npz or .npy)')
    cert.add_argument('--ref', help='Measured perturbed cells for column checks')
    cert.add_argument('--obs-key', '--pert-key', dest='pert_key', default='perturbation')
    cert.add_argument('--control-label', '--ctrl-label', dest='ctrl_label', default='control')
    cert.add_argument('--layer', help='Matrix layer in prediction, control and reference .h5ad files (default: X)')
    cert.add_argument('--ctrl-layer', help='Control .h5ad layer (default: --layer or X)')
    cert.add_argument('--pred-layer', help='Prediction .h5ad layer (default: --layer or X)')
    cert.add_argument('--ref-layer', help='Reference .h5ad layer (default: --layer or X)')
    cert.add_argument('-s', type=float, default=1e4)
    cert.add_argument('--fdr', type=float, default=0.05)
    cert.add_argument('--max-null-rate', type=float, default=0.05)
    cert.add_argument('--max-jensen', type=float, default=0.05)
    cert.add_argument('--min-dispersion', type=float, default=0.5)
    cert.add_argument('--max-bridge-drift', type=float, default=0.05)
    cert.add_argument('--families', help='JSON gene to family ids')
    cert.add_argument('--train-genes', help='JSON list of training perturbation genes')
    cert.add_argument('-o', dest='output', help='Markdown report path')
    cert.add_argument('--json', dest='json_path', help='JSON certificate path')
    cert.add_argument('--allow-gene-intersection', action='store_true')
    args = parser.parse_args(argv)
    if hasattr(args, 's'):
        _finite_number('normalization', args.s, min_inclusive=False)
    if args.command == 'certify':
        from .certify import certify_files
        report = certify_files(args.prediction, args.ctrl, ref_path=args.ref, pert_key=args.pert_key,
                               ctrl_label=args.ctrl_label, layer=args.layer, ctrl_layer=args.ctrl_layer,
                               pred_layer=args.pred_layer, ref_layer=args.ref_layer, families_path=args.families,
                               train_path=args.train_genes, normalization=args.s, fdr=args.fdr,
                               max_null_rate=args.max_null_rate, max_jensen=args.max_jensen,
                               min_dispersion=args.min_dispersion, max_bridge_drift=args.max_bridge_drift,
                               allow_gene_intersection=args.allow_gene_intersection)
        if args.output:
            report.to_markdown(args.output)
        if args.json_path:
            report.to_json(args.json_path)
        print(report.badge)
        for name, gate in report.gates.items():
            state = {True: 'pass', False: 'FAIL', None: 'n/a'}[gate['passed']]
            print(f'  {name}: {state}')
        if not report.passed:
            print(report.gates['non_integer']['message'] if not report.gates['non_integer']['passed'] else '')
        return 0 if report.passed else 1
    if args.command == 'realize':
        if args.layer is not None and args.ctrl_layer is not None and args.layer != args.ctrl_layer:
            parser.error('--layer and --ctrl-layer must agree when both are specified')
        if args.template_seed < 0:
            parser.error('--template-seed must be non-negative')
        if args.c and (args.preserve_cell_structure or args.clip_outliers):
            parser.error('-c cannot be combined with log-cloud structure or log clipping')
        if _is_h5ad(args.control, args.prediction, args.output):
            from .h5ad import realize_h5ad
            out = realize_h5ad(args.control, args.prediction, args.output, pert_key=args.pert_key,
                               ctrl_label=args.ctrl_label, layer=args.layer, ctrl_layer=args.ctrl_layer,
                               pred_layer=args.pred_layer, normalization=args.s,
                               preserve_cell_structure=args.preserve_cell_structure,
                               clip_outliers=args.clip_outliers, template_cells=args.template_cells,
                               template_seed=args.template_seed,
                               allow_gene_intersection=args.allow_gene_intersection,
                               prediction_space='cpm' if args.c else 'log1p')
            summary = {k: v for k, v in out.uns['celldatum'].items() if k != 'certificate_json'}
            print(json.dumps(summary, allow_nan=False))
            return 0
        if args.template_cells is not None or args.template_seed != 0:
            parser.error('--template-cells and non-default --template-seed require .h5ad inputs')
        if args.allow_gene_intersection or any(x is not None for x in (args.layer, args.ctrl_layer, args.pred_layer)):
            parser.error('--allow-gene-intersection, --layer, --ctrl-layer and --pred-layer require .h5ad inputs')
        if args.preserve_cell_structure or args.clip_outliers:
            parser.error('--preserve-cell-structure and --clip-outliers require .h5ad inputs')
        key = 'target_cpm' if args.c else 'target_log_mean'
        result = realize_counts(_load(args.control, args.layer), **{key: _load(args.prediction)}, normalization=args.s)
        # Open the exact path so NumPy does not append a suffix silently.
        with Path(args.output).open('wb') as handle:
            np.savez_compressed(handle, counts=result.counts, column_totals=result.column_totals,
                                row_depths=result.row_depths,
                                certificate_json=np.array(json.dumps(result.to_dict())))
        print(json.dumps(result.to_dict(), allow_nan=False))
        return 0
    if args.command == 'audit':
        cert = audit_predictions(_load(args.prediction), _load(args.reference),
                                 control=None if args.control is None else _load(args.control),
                                 null=args.null, normalization=args.s)
        if Path(args.output).suffix == '.md':
            cert.to_markdown(args.output)
        else:
            cert.to_json(args.output)
        print(cert.to_json(), end='')
        return 0
    train, test, families = [json.loads(Path(p).read_text()) for p in (args.train, args.test, args.families)]
    result = check_family_overlap(train, test, families)
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        Path(args.output).write_text(text)
    print(text, end='')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
