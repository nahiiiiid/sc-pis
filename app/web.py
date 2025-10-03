from flask import Flask, request, render_template, jsonify
from .config import Config
from .engine.scorer import HybridScorer
from .engine.explain import highlight_similar_regions, colorized_side_by_side
import os
from difflib import HtmlDiff, SequenceMatcher

def allowed_file(filename: str) -> bool:
    if '.' not in filename:
        return False
    ext = '.' + filename.rsplit('.', 1)[1].lower()
    return ext in Config.ALLOWED_EXTENSIONS

def _parse_threshold(raw, default_fraction: float) -> float:
    """Normalize user input to a fraction in [0,1].
    Examples:
      '80'   -> 0.80
      '0.8'  -> 0.80
      '120'  -> 1.00 (clamped)
      'bad'  -> default_fraction
    """
    try:
        t = float(raw)
    except (TypeError, ValueError):
        return max(0.0, min(1.0, float(default_fraction)))
    # If the user typed a percent like 80, convert to 0.80
    if t > 1.0:
        t = t / 100.0
    # Clamp to [0,1]
    return max(0.0, min(1.0, t))

def create_app():
    app = Flask(__name__)
    app.config.from_object(Config)

    scorer = HybridScorer(Config.MODEL_NAME, device=Config.DEVICE, topk_matches=Config.TOPK_CHUNK_MATCHES)

    @app.route('/', methods=['GET'])
    def home():
        return render_template('index.html', config=Config)

    @app.route('/compare', methods=['POST'])
    def compare():
        method = request.form.get('method', 'hybrid')
        raw_thr = request.form.get('threshold', app.config.get('SIM_THRESHOLD', 0.8))
        threshold = _parse_threshold(raw_thr, app.config.get('SIM_THRESHOLD', 0.8))

        f1 = request.files.get('file1')
        f2 = request.files.get('file2')
        code1 = request.form.get('code1', '')
        code2 = request.form.get('code2', '')
        if (not f1 or not f2) and (not code1.strip() or not code2.strip()):
            return render_template('index.html', error="Provide both files or paste code.", config=Config), 400
        if f1 and f2:
            if not (allowed_file(f1.filename) and allowed_file(f2.filename)):
                return render_template('index.html', error="Unsupported file type.", config=Config), 400
            code1 = f1.read().decode('utf-8', errors='ignore')
            code2 = f2.read().decode('utf-8', errors='ignore')

        return _run_compare(app, scorer, code1, code2, method, threshold)

    @app.route('/compare_paste', methods=['POST'])
    def compare_paste():
        code1 = request.form.get('code1', '')
        code2 = request.form.get('code2', '')
        method = request.form.get('method', 'hybrid')
        raw_thr = request.form.get('threshold', app.config.get('SIM_THRESHOLD', 0.8))
        threshold = _parse_threshold(raw_thr, app.config.get('SIM_THRESHOLD', 0.8))

        if not code1.strip() or not code2.strip():
            return render_template('index.html', error="Paste code in both boxes.", config=Config), 400
        return _run_compare(app, scorer, code1, code2, method, threshold)

    @app.route('/api/compare', methods=['POST'])
    def api_compare():
        f1 = request.files.get('file1')
        f2 = request.files.get('file2')
        if not f1 or not f2:
            return jsonify({"error": "Both files required"}), 400
        code1 = f1.read().decode('utf-8', errors='ignore')
        code2 = f2.read().decode('utf-8', errors='ignore')
        report = scorer.score(code1, code2)
        spans = highlight_similar_regions(code1, code2)
        return jsonify({
            "threshold": Config.SIM_THRESHOLD,
            "ensemble_score": report['ensemble_score'],
            "components": report['components'],
            "chunk_matches": report['chunks']['topk_matches'],
            "spans": spans['spans']
        })

    return app

def _run_compare(app, scorer, code1: str, code2: str, method: str, threshold: float):
    report = scorer.score(code1, code2)
    spans = highlight_similar_regions(code1, code2)
    emb = float(report['components']['embedding_cos'])
    tfidf = float(report['components']['tfidf_cos'])
    fp = float(report['components']['fp_overlap'])
    ensemble = float(report['ensemble_score'])
    ratio = SequenceMatcher(None, code1, code2).ratio()

    method = (method or 'hybrid').lower()
    if method == 'tfidf':
        final = tfidf
    elif method in ('codebert', 'embedding', 'embeddings', 'embedding_cos'):
        final = emb
    elif method in ('fingerprint', 'fp', 'winnowing'):
        final = fp
    else:
        method = 'hybrid'
        final = ensemble

    suspicious = final >= threshold  # threshold is a fraction (0..1)

    diff_maker = HtmlDiff(wrapcolumn=88)
    diff_html = diff_maker.make_table(
        code1.splitlines(), code2.splitlines(),
        fromdesc='Left (A)', todesc='Right (B)',
        context=True, numlines=2
    )
    colored = colorized_side_by_side(code1, code2)

    return render_template(
        'result.html',
        suspicious=suspicious,
        method=method,
        threshold=round(threshold * 100, 2),   # display as %
        final_score=round(final * 100, 2),
        components={
            "embedding_cos": round(emb * 100, 2),
            "tfidf_cos": round(tfidf * 100, 2),
            "fp_overlap": round(fp * 100, 2),
            "diff_ratio": round(ratio * 100, 2),
            "ensemble": round(ensemble * 100, 2)
        },
        chunk_matches=report['chunks']['topk_matches'],
        spans=spans['spans'],
        code1=code1, code2=code2,
        diff_html=diff_html,
        a_colored=colored['a_html'],
        b_colored=colored['b_html']
    )

if __name__ == '__main__':
    app = create_app()
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', '5000')), debug=True)
