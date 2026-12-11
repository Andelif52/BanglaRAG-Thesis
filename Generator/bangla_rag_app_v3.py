#!/usr/bin/env python3
"""Local Streamlit frontend for the Bangla RAG Backend V3.
Place alongside bangla_rag_backend_v3.py in Andelif/Generator.
Launch with the existing thesis Python environment, not a new environment.
No experiment files, model weights, ranking formulas or prompts are modified.
"""
from __future__ import annotations

import gc
import html
import re
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
import bangla_rag_backend_v3 as rag

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / 'streamlit_outputs' / 'live_queries_gui_v3.jsonl'
METHODS = rag.METHODS
LABELS = {
    'none': 'Qwen only — No retrieval',
    'bm25': 'BM25 — Sparse baseline',
    'mm50': 'BM25 Top-50 + mMARCO MiniLM reranker',
    'bge50': 'BM25 Top-50 + BGE reranker (raw logits)',
    'e5': 'Dense multilingual E5-base',
    'bge': 'Dense BGE-M3',
    'rrfe5': 'RRF — BM25 + E5',
    'rrfbge': 'RRF — BM25 + BGE-M3',
    'bge100': 'BM25 Top-100 + BGE CrossEncoder',
    'exp10': 'Experiment 10 — RRF + BGE CrossEncoder',
}
DETAIL = {
    'none': 'Generator-only control; no corpus passages are supplied.',
    'bm25': 'Full-corpus whitespace BM25; rank up to 200 candidates.',
    'mm50': 'BM25 top 50 → mMARCO MiniLM cross-encoder (raw logits).',
    'bge50': 'BM25 top 50 → BGE cross-encoder (raw logits).',
    'e5': 'Normalized E5 embeddings; exact FAISS top 50.',
    'bge': 'Normalized BGE-M3 embeddings; exact FAISS top 50.',
    'rrfe5': 'BM25 top 50 + E5 top 50 → RRF (k=60) → top 50.',
    'rrfbge': 'BM25 top 50 + BGE-M3 top 50 → RRF (k=60) → top 50.',
    'bge100': 'BM25 top 100 → BGE CrossEncoder reranking.',
    'exp10': 'BM25 top 50 + BGE-M3 top 50 → RRF (k=60) → top 50 → BGE CrossEncoder.',
}
assert set(LABELS) == set(DETAIL) == set(METHODS)


class LiveEngine:
    """One mutable backend per server; serialize all requests including init."""
    def __init__(self, root=ROOT, output=OUTPUT, factory=rag.Backend):
        self.root = root
        self.output = output
        self.factory = factory
        self.backend = None
        self.lock = threading.Lock()

    def run(self, question, methods, k, sequential=False, progress=None):
        question = question.strip()
        methods = list(methods)
        if not question or not 1 <= len(methods) <= 2 or len(set(methods)) != len(methods):
            raise ValueError('Enter a question and select one or two distinct configurations.')
        if any(m not in METHODS for m in methods) or not 1 <= k <= 5:
            raise ValueError('Invalid method or context count.')
        batch = dict(run_id=uuid.uuid4().hex, question=question, methods=methods,
                     top_k=k, sequential=bool(sequential), initialization_seconds=0.0,
                     results=[], errors=[], log_warnings=[])
        notify = progress or (lambda message: None)
        with self.lock:
            start = time.perf_counter()
            # Check the digest every batch, even if the instance already exists.
            # Never replace the chosen generator if it is missing.
            if self.backend is None:
                notify('Verifying frozen corpus and initializing Backend V3…')
                t = time.perf_counter()
                self.backend = self.factory(self.root, sequential=sequential)
                batch['initialization_seconds'] = time.perf_counter() - t
            else:
                rag.verify_generator()
            self.backend.sequential = bool(sequential)
            for i, method in enumerate(methods, 1):
                notify(f'Running {i}/{len(methods)}: {LABELS[method]}…')
                try:
                    t = time.perf_counter()
                    result = self.backend.answer(question, method, k)
                    # Preserve the V3 result and distinguish UI timing/logs from experiment logs.
                    result = dict(result, run_id=batch['run_id'], interface='streamlit',
                                  requested_top_k=k, comparison_position=i,
                                  utc_timestamp=datetime.now(timezone.utc).isoformat(),
                                  request_elapsed_seconds=time.perf_counter()-t)
                    batch['results'].append(result)
                    try:
                        self.output.parent.mkdir(parents=True, exist_ok=True)
                        with self.output.open('a', encoding='utf-8') as f:
                            f.write(json.dumps(result, ensure_ascii=False, allow_nan=False)+'\n')
                    except (OSError, ValueError) as exc:
                        batch['log_warnings'].append(f'{method}: log write failed: {exc}')
                except Exception as exc:
                    batch['errors'].append(dict(method=method, error=f'{type(exc).__name__}: {exc}'))
                    # Do not automatically rerun or substitute a different model after failure.
                    break
            if batch['errors']:
                # The exception frame is now released; discard CPU cache after failure.
                try:
                    self.backend.clear_cpu()
                    gc.collect()
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception as exc:
                    batch['log_warnings'].append(f'Cleanup warning: {exc}')
            batch['elapsed_seconds'] = time.perf_counter()-start
        return batch


@st.cache_resource(show_spinner=False)
def get_engine():
    # Only the engine is cached, not retrieval results, prompts or generated answers.
    return LiveEngine()


def seconds(x):
    return f'{float(x):.2f} s'


# Presentation-only styles. Native widgets use the light theme set at launch.
STYLE = """
<style>
.rag-question, .rag-answer {
    box-sizing: border-box;
    border: 1px solid #CBD9DE;
    border-radius: 14px;
    padding: 18px 22px;
    margin: 6px 0 18px;
    color: #203640;
    background: #EDF4F6;
}
.rag-answer {
    background: #F2F7F3;
    border-color: #C8DCCF;
    border-left: 4px solid #527C68;
}
.rag-label {
    color: #465D65;
    font-size: 0.84rem;
    font-weight: 650;
    letter-spacing: 0.035em;
    margin: 0 0 8px;
}
.rag-value {
    font-family: "Noto Sans Bengali", "Nirmala UI", "Vrinda", sans-serif;
    font-size: clamp(1.30rem, 2vw, 1.65rem);
    font-weight: 700;
    line-height: 1.65;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    margin: 0;
}
.rag-question .rag-value { font-size: clamp(1.45rem, 2.3vw, 1.9rem); }
[data-testid="stTextArea"] textarea {
    font-family: "Noto Sans Bengali", "Nirmala UI", "Vrinda", sans-serif;
    font-size: 1.15rem;
    line-height: 1.6;
}
</style>
"""


def prominent_text(label, value, kind):
    # Escape user/model strings before allowing our static HTML wrapper.
    # The card itself is bold, so paired Markdown bold markers are redundant.
    display = str(value)
    if kind == 'answer':
        display = re.sub(r'\*\*(.+?)\*\*', r'\1', display, flags=re.DOTALL)
    st.markdown(
        f'<div class="rag-{kind}"><div class="rag-label">{html.escape(label)}</div>'
        f'<div class="rag-value">{html.escape(display)}</div></div>',
        unsafe_allow_html=True,
    )


def answer_panel(result):
    prominent_text('GENERATED ANSWER', result['answer'] or '(Empty answer)', 'answer')
    st.markdown(f"**{LABELS[result['method']]}**")
    st.caption(f"Generator: {result['generator']}")


def result_panel(result):
    method = result['method']
    st.caption(DETAIL[method])
    for flag in result.get('flags', []):
        st.warning(str(flag))
    a, b, c = st.columns(3)
    a.metric('Retrieval', seconds(result['retrieval_seconds']))
    b.metric('Generation', seconds(result['generation_seconds']))
    c.metric('Total', seconds(result['wall_seconds']))
    st.caption('Backend timings include applicable loading, exclude initial corpus verification and UI rendering.')
    passages = result.get('passages', [])
    st.markdown(f'**Supplied evidence ({len(passages)})**')
    if not passages:
        st.info('No retrieval context was supplied to Qwen.')
    for i, passage in enumerate(passages, 1):
        with st.expander(f'{i}. {passage.get("title") or passage["chunk_id"]}', expanded=False):
            st.text(f'Chunk: {passage["chunk_id"]}\nDocument: {passage.get("doc_id", "")}\nScore: {passage["score"]:.8g}\nSource: {passage.get("source", "")}')
            st.write(passage['text'])
    if passages:
        st.caption('Scores are method-specific, not calibrated probabilities or comparable across different retrievers. These are the passages supplied by the backend, not verified citations.')
    with st.expander('Full returned ranking and diagnostics'):
        ids = result.get('ranked_chunk_ids', [])
        scores = result.get('ranked_scores', [])
        if ids:
            st.dataframe([{'Rank': i, 'Chunk ID': cid, 'Score': score}
                          for i, (cid, score) in enumerate(zip(ids, scores), 1)],
                         hide_index=True, width="stretch")
        size = result.get('generator_loaded_size_bytes')
        vram = result.get('generator_vram_bytes')
        st.write({'Generator': result['generator'], 'Reported prompt tokens': result.get('prompt_tokens'),
                  'Reported cached prompt tokens': result.get('cached_prompt_tokens'),
                  'Output tokens': result.get('output_tokens'), 'Stop reason': result.get('done_reason'),
                  'Fully GPU-resident after generation': bool(size) and size == vram,
                  'Backend': result.get('backend_version'), 'Sequential loading': result.get('sequential')})
        if result.get('resource_events'):
            st.json(result['resource_events'], expanded=False)


def render_batch(batch):
    st.divider()
    st.caption('LATEST SUBMISSION · LIVE RESULTS')
    prominent_text('QUESTION', batch['question'], 'question')
    by_method = {r['method']: r for r in batch['results']}
    errors = {r['method']: r['error'] for r in batch['errors']}
    # Render both answers before any evidence or diagnostics. Separate rows
    # keep the comparison's technical sections aligned below the answer area.
    columns = st.columns(len(batch['methods']))
    for col, method in zip(columns, batch['methods']):
        with col:
            if method in by_method:
                answer_panel(by_method[method])
            else:
                st.error(errors.get(method, 'Not run because a previous configuration failed.'))
                st.markdown(f'**{LABELS[method]}**')
    st.caption(f'Requested context: top {batch["top_k"]} · Batch elapsed: {seconds(batch["elapsed_seconds"])} · One-time initialization: {seconds(batch["initialization_seconds"])}')
    st.divider()
    columns = st.columns(len(batch['methods']))
    for col, method in zip(columns, batch['methods']):
        with col:
            if method in by_method:
                result_panel(by_method[method])
    if len(batch['results']) == 2:
        st.markdown('#### Comparison summary')
        rows = []
        for r in batch['results']:
            rows.append({'Configuration': LABELS[r['method']], 'Evidence passages': len(r['passages']),
                         'Retrieval (s)': round(r['retrieval_seconds'], 3),
                         'Generation (s)': round(r['generation_seconds'], 3),
                         'Total (s)': round(r['wall_seconds'], 3)})
        st.dataframe(rows, hide_index=True, width="stretch")
        x, y = batch['results']
        st.caption('Same question and generator settings for both runs. Execution is sequential; warm-up, resource loading and caching can affect timings. Answer quality is not automatically graded.')
        if x['passages'] and y['passages']:
            common = set(p['chunk_id'] for p in x['passages']) & set(p['chunk_id'] for p in y['passages'])
            st.write(f'Shared supplied evidence chunks: {len(common)}')
    for message in batch['log_warnings']:
        st.warning(message)
    st.download_button('Export this submission (JSON)',
                       data=json.dumps(batch, ensure_ascii=False, indent=2, allow_nan=False),
                       file_name=f'live_rag_{batch["run_id"][:12]}.json', mime='application/json',
                       key='download_'+batch['run_id'])
    st.caption(f'Completed results are appended to {OUTPUT.relative_to(HERE)}. No existing experiment logs are overwritten.')


def main():
    st.set_page_config(page_title='Bangla RAG | Retrieval Lab', page_icon='📚', layout='wide')
    st.markdown(STYLE, unsafe_allow_html=True)
    st.title('Bangla RAG · Retrieval Lab')
    st.markdown('বাংলা প্রশ্নোত্তর ও রিট্রিভাল তুলনা')
    st.caption('A Comparative Evaluation Framework for Sparse, Dense, and Hybrid Retrieval in Bangla RAG Systems')
    a, b, c = st.columns(3)
    a.metric('Corpus chunks', f'{rag.N:,}')
    b.metric('Configurations', len(METHODS))
    c.metric('Generator', 'Qwen3.5-4B')
    with st.sidebar:
        st.header('Experiment controls')
        mode = st.radio('Mode', ['Single retriever', 'Side-by-side comparison'])
        k = st.slider('Evidence passages (top-k)', 1, 5, 3)
        st.caption('Default 3 matches the V2 verification. Long inputs may exceed the context budget.')
        sequential = st.checkbox('Conservative sequential GPU loading', value=False)
        st.caption('Default uses V2 memory guards. Enable if GPU memory errors occur.')
        st.divider()
        st.markdown('**Fixed generation settings**')
        st.code(f'{rag.GEN}\nTemperature: {rag.OPTIONS["temperature"]}\nSeed: {rag.OPTIONS["seed"]}\nContext: {rag.OPTIONS["num_ctx"]}\nMax output: {rag.OPTIONS["num_predict"]}\nThinking: disabled', language=None)
        st.caption('Live full-corpus retrieval · Frozen indexes · Local Ollama · Backend V3')
        with st.expander('About the demo'):
            st.write('All 9 retrieval methods and the generator-only baseline are available. Each submission runs a new query; only resource objects are retained across reruns. Questions are independent, without chat history in the prompt.')
    comparison = mode == 'Side-by-side comparison'
    with st.form('query_form', clear_on_submit=False):
        q = st.text_area('আপনার প্রশ্ন লিখুন / Enter a question',
                         placeholder='বাংলাদেশের জাতীয় সংসদ ভবনের স্থপতি কে?', height=100, key='question')
        keys = list(METHODS)
        if comparison:
            left, right = st.columns(2)
            m1 = left.selectbox('Configuration A', keys, index=keys.index('none'), format_func=LABELS.get, key='compare_a')
            m2 = right.selectbox('Configuration B', keys, index=keys.index('exp10'), format_func=LABELS.get, key='compare_b')
            selected = [m1, m2]
        else:
            selected = [st.selectbox('Retrieval configuration', keys, index=keys.index('exp10'), format_func=LABELS.get, key='single_method')]
        submit = st.form_submit_button('Run live comparison' if comparison else 'Generate answer', type='primary', width="stretch")
    if submit:
        # Clear stale display on invalid submission or initialization failure.
        st.session_state.pop('last_batch', None)
        if not q.strip():
            st.warning('Please enter a question.')
        elif len(set(selected)) != len(selected):
            st.warning('Choose two different configurations.')
        else:
            with st.spinner('Processing live request; the first request also verifies the corpus…'):
                status = st.empty()
                try:
                    batch = get_engine().run(q, selected, k, sequential, progress=status.info)
                    st.session_state['last_batch'] = batch
                except Exception as exc:
                    st.error(f'Could not initialize or run the backend: {type(exc).__name__}: {exc}')
                    st.caption('Ensure Ollama is running, use the thesis venv, and run the V3 --check command if needed.')
                finally:
                    status.empty()
    if 'last_batch' in st.session_state:
        render_batch(st.session_state['last_batch'])
    else:
        st.info('Enter a question and choose a configuration. The first request verifies the frozen corpus; subsequent requests reuse that backend instance.')
    st.divider()
    st.caption('Research demonstration · Independent questions · No automatic correctness claim · Local execution')


if __name__ == '__main__':
    main()
