
const $ = id => document.getElementById(id);


// ==========================================
// GLOBAL SETTINGS
// ==========================================

let mode = 'text';
let isAnalyzing = false;
let loadingTimer = null;

const REQUEST_TIMEOUTS = {
    text: 120000,
    url: 180000,
    video: 300000
};

const MAX_VIDEO_SIZE = 100 * 1024 * 1024;


// ==========================================
// HTML SECURITY
// ==========================================

const escapeHTML = value =>
    String(value ?? '').replace(
        /[&<>"']/g,
        c => ({
            '&': '&amp;',
            '<': '&lt;',
            '>': '&gt;',
            '"': '&quot;',
            "'": '&#39;'
        }[c])
    );


// ==========================================
// VERDICT COLORS
// ==========================================

function verdictTone(verdict) {

    const v = String(verdict || '')
        .toUpperCase()
        .trim();

    if (['LIKELY TRUE', 'TRUE'].includes(v)) {
        return 'true';
    }

    if ([
        'LIKELY FALSE OR MISLEADING',
        'FALSE'
    ].includes(v)) {
        return 'false';
    }

    if ([
        'MIXED EVIDENCE',
        'INCONCLUSIVE'
    ].includes(v)) {
        return 'mixed';
    }

    return 'neutral';
}


// ==========================================
// SAFE EVIDENCE LINKS
// ==========================================

function safeLink(url, label) {

    try {

        const u = new URL(url);

        if (!['https:', 'http:'].includes(u.protocol)) {
            return '';
        }

        return `
            <a class="source-link"
               href="${escapeHTML(u.href)}"
               target="_blank"
               rel="noopener noreferrer">

                <span>
                    ${escapeHTML(label || u.hostname)}
                </span>

                <span aria-hidden="true">↗</span>

            </a>
        `;

    } catch {

        return '';

    }
}


// ==========================================
// WEBSITE THEME
// ==========================================

function setStatus(label, tone) {

    $('status').textContent = label;

    $('status').className = `status ${tone}`;

    $('results').className =
        `results-card result-${tone}`;

    $('verify').dataset.verdict = tone;

    document.body.dataset.verdict = tone;
}


// ==========================================
// FORMAT PROCESSING TIME
// ==========================================

function formatTime(seconds) {

    if (seconds == null) {
        return 'Unavailable';
    }

    seconds = Number(seconds);

    if (!Number.isFinite(seconds) || seconds < 0) {
        return 'Unavailable';
    }

    if (seconds < 1) {
        return `${Math.round(seconds * 1000)} ms`;
    }

    if (seconds < 60) {
        return `${seconds.toFixed(1)} seconds`;
    }

    const minutes = Math.floor(seconds / 60);
    const remaining = Math.floor(seconds % 60);

    return `${minutes}m ${remaining}s`;
}


// ==========================================
// FORMAT MODEL SCORES
// ==========================================

function formatPercent(value) {

    if (value == null) {
        return 'Unavailable';
    }

    const number = Number(value);

    if (
        !Number.isFinite(number) ||
        number < 0 ||
        number > 1
    ) {
        return 'Unavailable';
    }

    return `${(number * 100).toFixed(1)}%`;
}


// ==========================================
// FORMAT ARTICLE DATE
// ==========================================

function formatDate(value) {

    if (!value) {
        return '';
    }

    const date = new Date(value);

    if (Number.isNaN(date.getTime())) {
        return String(value);
    }

    return date.toLocaleDateString('en-IN', {
        day: 'numeric',
        month: 'short',
        year: 'numeric',
        timeZone: 'UTC'
    });
}


// ==========================================
// LOADING TIMER
// ==========================================

function stopLoadingTimer() {

    if (loadingTimer !== null) {

        clearInterval(loadingTimer);

        loadingTimer = null;
    }
}


function startLoadingTimer(activeMode) {

    stopLoadingTimer();

    const start = performance.now();

    const messages = {

        text: {
            title: 'Verifying your claim',
            description:
                'Searching trusted sources and evaluating evidence.'
        },

        url: {
            title: 'Analyzing the article',
            description:
                'Extracting article content and verifying selected claims.'
        },

        video: {
            title: 'Analyzing your video',
            description:
                'Transcribing speech and checking factual claims.'
        }
    };

    const message = messages[activeMode];

    $('result-placeholder').innerHTML = `

        <div class="loading-ring"></div>

        <strong>${message.title}</strong>

        <p id="loading-description">
            ${message.description}
        </p>

        <div id="elapsed-time" style="
            margin-top:16px;
            font-size:26px;
            font-weight:700;
            font-variant-numeric:tabular-nums;
        ">
            0.0s
        </div>

        <p style="
            font-size:12px;
            opacity:.7;
        ">
            Elapsed processing time
        </p>
    `;

    loadingTimer = setInterval(() => {

        const elapsed =
            (performance.now() - start) / 1000;

        const timer = $('elapsed-time');

        if (timer) {
            timer.textContent =
                `${elapsed.toFixed(1)}s`;
        }

        const description =
            $('loading-description');

        if (!description) return;

        if (elapsed > 60) {

            description.textContent =
                'Some sources or models are taking longer to respond.';

        } else if (elapsed > 30) {

            description.textContent =
                'Analysis is still running. Article retrieval can take time.';

        } else if (elapsed > 10) {

            description.textContent =
                'Verification is in progress. Please wait for the evidence report.';
        }

    }, 100);
}


// ==========================================
// PERFORMANCE REPORT
// ==========================================

function renderPerformance(
    data,
    analysis,
    totalTime
) {

    const metrics =
        data.performance ||
        analysis.performance ||
        {};

    const backendTime =
        metrics.processing_time;

    const cached =
        metrics.cached === true;

    return `

        <div style="
            display:flex;
            flex-wrap:wrap;
            align-items:center;
            gap:8px;
            margin:12px 0 18px;
        ">

            <span style="
                border:1px solid rgba(128,128,128,.25);
                padding:7px 12px;
                border-radius:20px;
                font-size:12px;
                font-weight:600;
            ">
                ⚡ ${escapeHTML(formatTime(totalTime))}
            </span>

            ${Number.isFinite(backendTime) ? `

                <span style="
                    border:1px solid rgba(128,128,128,.25);
                    padding:7px 12px;
                    border-radius:20px;
                    font-size:12px;
                ">
                    Backend:
                    ${escapeHTML(formatTime(backendTime))}
                </span>

            ` : ''}

            ${cached ? `

                <span style="
                    background:rgba(22,163,74,.10);
                    color:#16a34a;
                    padding:7px 12px;
                    border-radius:20px;
                    font-size:12px;
                    font-weight:600;
                ">
                    ✓ Cached result
                </span>

            ` : ''}

        </div>
    `;
}


// ==========================================
// ARTICLE METADATA
// ==========================================

function renderArticleMetadata(article) {

    if (!article || !article.title) {
        return '';
    }

    const date = formatDate(article.date);

    const metadata = [
        date,
        article.author,
        article.word_count
            ? `${article.word_count} words`
            : ''
    ].filter(Boolean).join(' · ');

    return `

        <div style="
            border:1px solid rgba(128,128,128,.2);
            border-radius:14px;
            padding:15px;
            margin:0 0 18px;
        ">

            <div class="report-kicker">
                ANALYZED ARTICLE
            </div>

            <h4 style="
                margin:8px 0;
                font-size:16px;
            ">
                ${escapeHTML(article.title)}
            </h4>

            ${metadata ? `
                <p style="
                    font-size:12px;
                    opacity:.75;
                    margin:6px 0;
                ">
                    ${escapeHTML(metadata)}
                </p>
            ` : ''}

            ${article.final_url
                ? safeLink(
                    article.final_url,
                    'View original article'
                )
                : ''
            }

        </div>
    `;
}


// ==========================================
// EVIDENCE STANCE
// ==========================================

function getStanceInfo(stance) {

    switch (String(stance || '').toLowerCase()) {

        case 'supports':

            return {
                label: 'Supports claim',
                color: '#16a34a',
                background: 'rgba(22,163,74,.10)'
            };

        case 'contradicts':

            return {
                label: 'Contradicts claim',
                color: '#dc2626',
                background: 'rgba(220,38,38,.10)'
            };

        case 'mixed':

            return {
                label: 'Mixed evidence',
                color: '#b45309',
                background: 'rgba(217,119,6,.10)'
            };

        default:

            return {
                label: 'Neutral evidence',
                color: '#64748b',
                background: 'rgba(100,116,139,.10)'
            };
    }
}


// ==========================================
// INDIVIDUAL EVIDENCE CARD
// ==========================================

function renderEvidenceSource(evidence) {

    const stance =
        getStanceInfo(evidence.stance);

    const fullArticle =
        evidence.evidence_type === 'full_article';

    const sourceType = fullArticle
        ? 'Full article passage'
        : 'Search snippet';

    const date =
        formatDate(evidence.date);

    const passage =
        String(evidence.passage || '').trim();

    const score =
        formatPercent(evidence.stance_score);

    const relevance =
        formatPercent(evidence.relevance);

    const nli = evidence.nli_scores || {};

    return `

        <div style="
            border:1px solid rgba(128,128,128,.22);
            border-radius:12px;
            padding:14px;
            margin:10px 0;
            background:rgba(128,128,128,.035);
        ">

            <div style="
                display:flex;
                align-items:center;
                flex-wrap:wrap;
                gap:7px;
                margin-bottom:10px;
            ">

                <span style="
                    color:${stance.color};
                    background:${stance.background};
                    border-radius:20px;
                    padding:5px 9px;
                    font-size:11px;
                    font-weight:700;
                ">
                    ${stance.label}
                </span>

                <span style="
                    border:1px solid rgba(128,128,128,.2);
                    border-radius:20px;
                    padding:5px 9px;
                    font-size:11px;
                ">
                    ${sourceType}
                </span>

            </div>

            <p style="
                font-size:11px;
                opacity:.7;
                margin:6px 0;
            ">
                ${escapeHTML(evidence.domain || 'Source')}
                ${date ? ` · ${escapeHTML(date)}` : ''}
            </p>

            ${safeLink(
                evidence.url,
                evidence.title ||
                evidence.domain ||
                'Open evidence source'
            )}

            ${passage ? `

                <div style="
                    margin-top:12px;
                    padding:12px;
                    border-left:3px solid ${stance.color};
                    border-radius:0 8px 8px 0;
                    background:${stance.background};
                    font-size:13px;
                    line-height:1.7;
                    white-space:pre-wrap;
                    overflow-wrap:anywhere;
                ">
                    ${escapeHTML(passage)}
                </div>

            ` : ''}

            <div style="
                display:flex;
                flex-wrap:wrap;
                gap:10px;
                margin-top:12px;
                font-size:11px;
                opacity:.8;
            ">

                <span>
                    NLI stance score:
                    <b>${escapeHTML(score)}</b>
                </span>

                <span>
                    Keyword relevance:
                    <b>${escapeHTML(relevance)}</b>
                </span>

            </div>

            <details style="
                margin-top:12px;
                font-size:12px;
            ">

                <summary style="cursor:pointer;">
                    View model scores
                </summary>

                <div style="
                    display:grid;
                    grid-template-columns:1fr;
                    gap:9px;
                    margin-top:10px;
                ">

                    ${renderScoreBar(
                        'Entailment',
                        nli.entailment,
                        '#16a34a'
                    )}

                    ${renderScoreBar(
                        'Contradiction',
                        nli.contradiction,
                        '#dc2626'
                    )}

                    ${renderScoreBar(
                        'Neutral',
                        nli.neutral,
                        '#64748b'
                    )}

                </div>

                <p style="
                    font-size:10px;
                    opacity:.7;
                    margin-top:10px;
                ">
                    Maximum model scores across evaluated
                    passages. These may not sum to 100%
                    and are not factual truth probabilities.
                </p>

            </details>

        </div>
    `;
}


// ==========================================
// NLI SCORE BAR
// ==========================================

function renderScoreBar(label, value, color) {

    const number = Number(value);

    const valid =
        value != null &&
        Number.isFinite(number) &&
        number >= 0 &&
        number <= 1;

    const width = valid
        ? number * 100
        : 0;

    return `

        <div>

            <div style="
                display:flex;
                justify-content:space-between;
                margin-bottom:5px;
                font-size:11px;
            ">

                <span>${escapeHTML(label)}</span>

                <b>
                    ${escapeHTML(formatPercent(value))}
                </b>

            </div>

            <div style="
                height:6px;
                border-radius:8px;
                background:rgba(128,128,128,.15);
                overflow:hidden;
            ">

                <div style="
                    height:100%;
                    width:${width}%;
                    background:${color};
                    border-radius:8px;
                "></div>

            </div>

        </div>
    `;
}


// ==========================================
// VERIFICATION STATISTICS
// ==========================================

function renderVerificationStats(signals) {

    signals = signals || {};

    const sources =
        signals.sources_evaluated ?? 0;

    const articles =
        signals.full_article_sources ?? 0;

    const pairs =
        signals.nli_pairs ?? 0;

    return `

        <div style="
            display:grid;
            grid-template-columns:repeat(3,minmax(0,1fr));
            gap:8px;
            margin:12px 0 18px;
        ">

            ${[
                ['Sources evaluated', sources],
                ['Full articles', articles],
                ['NLI pairs', pairs]
            ].map(([label, value]) => `

                <div style="
                    border:1px solid rgba(128,128,128,.2);
                    border-radius:12px;
                    padding:12px 7px;
                    text-align:center;
                ">

                    <b style="
                        display:block;
                        font-size:22px;
                    ">
                        ${escapeHTML(value)}
                    </b>

                    <span style="
                        font-size:10px;
                        opacity:.75;
                    ">
                        ${escapeHTML(label)}
                    </span>

                </div>

            `).join('')}

        </div>
    `;
}


// ==========================================
// VIDEO TRANSCRIPT
// ==========================================

function renderTranscript(data) {

    if (!data.transcript) {
        return '';
    }

    const info =
        data.transcription || {};

    const metadata = [

        info.model
            ? `Whisper ${info.model}`
            : '',

        info.word_count
            ? `${info.word_count} words`
            : '',

        info.processing_time != null
            ? formatTime(info.processing_time)
            : ''

    ].filter(Boolean).join(' · ');

    return `

        <details class="transcript">

            <summary>
                View video transcript
                <span>⌄</span>
            </summary>

            ${metadata ? `

                <p style="
                    font-size:11px;
                    opacity:.7;
                ">
                    ${escapeHTML(metadata)}
                </p>

            ` : ''}

            <p>
                ${escapeHTML(data.transcript)}
            </p>

            <p style="
                font-size:11px;
                opacity:.7;
            ">
                Speech recognition can contain errors.
                Visual content is not independently verified.
            </p>

        </details>
    `;
}


// ==========================================
// DISTILBERT CLASSIFICATION
// ==========================================

function renderClassification(data, analysis) {

    const classification =
        analysis.classification ||
        data.classification;

    if (!classification) {

        if (!analysis.classification_error) {
            return '';
        }

        return `

            <div class="model-panel">

                <div>

                    <span class="model-kicker">
                        SECONDARY ML CLASSIFIER
                    </span>

                    <h4>Unavailable</h4>

                    <p>
                        ${escapeHTML(
                            analysis.classification_error
                        )}
                    </p>

                </div>

            </div>
        `;
    }

    const prediction = String(
        classification.prediction || 'UNKNOWN'
    ).toUpperCase();

    const scores =
        classification.scores || {};

    const score =
        formatPercent(scores[prediction]);

    return `

        <div class="model-panel">

            <div style="width:100%;">

                <span class="model-kicker">
                    DISTILBERT · TEXT CLASSIFICATION
                </span>

                <h4>
                    ${escapeHTML(prediction)}
                </h4>

                <p>
                    Classifier score:
                    ${escapeHTML(score)}
                </p>

                <div style="
                    display:grid;
                    gap:10px;
                    margin:16px 0;
                ">

                    ${renderScoreBar(
                        'REAL pattern',
                        scores.REAL,
                        '#22c55e'
                    )}

                    ${renderScoreBar(
                        'FAKE pattern',
                        scores.FAKE,
                        '#ef4444'
                    )}

                </div>

                <p style="
                    font-size:12px;
                    line-height:1.6;
                ">

                    This model detects patterns learned
                    from its training dataset. Its score
                    is not the probability that the news
                    is factually true or false.

                    <br><br>

                    The evidence-based verdict above
                    is evaluated independently.

                </p>

            </div>

        </div>
    `;
}


// ==========================================
// CLAIM CARD
// ==========================================

function renderClaim(item, index, total) {

    const tone =
        verdictTone(item.verdict);

    const evidence =
        Array.isArray(item.evidence)
            ? item.evidence
            : [];

    const signals =
        item.signals || {};

    const reasons =
        Array.isArray(item.reasons)
            ? item.reasons.join(' ')
            : String(item.reasons || '');

    const supporting =
        signals.supporting_sources ?? 0;

    const contradicting =
        signals.contradicting_sources ?? 0;

    const sources = evidence.map(
        renderEvidenceSource
    ).join('');

    return `

        <article class="claim-card ${tone}">

            <div class="claim-top">

                <span class="claim-number">

                    ${String(index + 1).padStart(2, '0')}
                    /
                    ${String(total).padStart(2, '0')}

                </span>

                <span class="verdict-pill ${tone}">

                    ${escapeHTML(
                        item.verdict || 'UNVERIFIED'
                    )}

                </span>

            </div>

            <p class="claim-text">

                ${escapeHTML(
                    item.claim || 'No claim extracted'
                )}

            </p>

            <p class="claim-reason">

                ${escapeHTML(
                    reasons || 'No explanation provided.'
                )}

            </p>

            <div style="
                display:flex;
                flex-wrap:wrap;
                gap:10px;
                margin:12px 0;
                font-size:12px;
            ">

                <span style="color:#16a34a;">
                    ✓ ${escapeHTML(supporting)} supporting
                </span>

                <span style="color:#dc2626;">
                    ✕ ${escapeHTML(contradicting)} contradicting
                </span>

            </div>

            ${evidence.length ? `

                <details class="evidence-details">

                    <summary>

                        ${evidence.length}
                        evidence
                        ${evidence.length === 1
                            ? 'source'
                            : 'sources'
                        }

                        <span>⌄</span>

                    </summary>

                    <div class="source-list">

                        ${sources}

                    </div>

                </details>

            ` : `

                <div class="no-evidence">

                    No accepted evidence for this claim.
                    This does not establish that it is false.

                </div>

            `}

        </article>
    `;
}


// ==========================================
// MAIN RESULT RENDERING
// ==========================================

function render(data, totalTime) {

    const analysis =
        data.analysis || data;

    const claims =
        Array.isArray(analysis.claim_results)
            ? analysis.claim_results
            : analysis.claim
                ? [analysis]
                : [];

    const tones = claims.map(
        item => verdictTone(item.verdict)
    );

    let overallTone = 'neutral';

    if (claims.length === 1) {

        overallTone = tones[0];

    } else if (claims.length > 1) {

        if (tones.every(t => t === 'true')) {

            overallTone = 'true';

        } else if (tones.every(t => t === 'false')) {

            overallTone = 'false';

        } else if (
            tones.includes('mixed') ||
            (
                tones.includes('true') &&
                tones.includes('false')
            )
        ) {

            overallTone = 'mixed';
        }
    }

    const label = claims.length > 1

        ? overallTone === 'true'
            ? 'CHECKED CLAIMS SUPPORTED'

            : overallTone === 'false'
                ? 'CHECKED CLAIMS CONTRADICTED'

                : 'MULTIPLE CLAIMS'

        : analysis.verdict || 'UNVERIFIED';

    setStatus(label, overallTone);

    $('result-placeholder')
        .classList.add('hidden');

    $('result-body')
        .classList.remove('hidden');

    const counts = {
        true: 0,
        false: 0,
        mixed: 0,
        neutral: 0
    };

    tones.forEach(t => counts[t]++);

    let html = `

        <div class="report-intro">

            <div class="report-kicker">
                EVIDENCE-BASED VERIFICATION
            </div>

            <h4>

                ${claims.length}

                ${claims.length === 1
                    ? 'claim'
                    : 'claims'
                }

                examined

            </h4>

            <p>

                Selected claims are assessed against
                retrieved evidence, independently
                of the text classifier.

            </p>

        </div>
    `;

    // Processing time.

    html += renderPerformance(
        data,
        analysis,
        totalTime
    );

    // Article information.

    html += renderArticleMetadata(
        data.article
    );

    // Claim statistics.

    html += `

        <div class="stat-grid">

            <div class="stat true">
                <b>${counts.true}</b>
                <span>Supported</span>
            </div>

            <div class="stat false">
                <b>${counts.false}</b>
                <span>Contradicted</span>
            </div>

            <div class="stat neutral">
                <b>
                    ${counts.neutral + counts.mixed}
                </b>
                <span>Unresolved</span>
            </div>

        </div>
    `;

    // Backend verification statistics.

    html += renderVerificationStats(
        analysis.signals
    );

    // Video transcript.

    html += renderTranscript(data);

    // Claim-by-claim report.

    if (claims.length) {

        html += `

            <div class="results-section-title">
                CLAIM-BY-CLAIM FINDINGS
            </div>
        `;

        claims.forEach((item, index) => {

            html += renderClaim(
                item,
                index,
                claims.length
            );

        });

    } else {

        html += `

            <div class="no-evidence">

                No suitable factual claims could
                be extracted from the submitted content.

                Try submitting a specific statement
                containing a person, event, date
                or measurable fact.

            </div>
        `;
    }

    // Secondary text classification.

    html += renderClassification(
        data,
        analysis
    );

    // Final disclaimer.

    html += `

        <p class="report-footnote">

            TruthLens verifies selected claims,
            not every statement in the content.
            Retrieved sources may be incomplete
            or inaccurate. Always inspect the
            original evidence before relying
            on a verdict.

        </p>
    `;

    $('result-body').innerHTML = html;

    $('results').scrollIntoView({
        behavior: 'smooth',
        block: 'start'
    });
}


// ==========================================
// ERROR HANDLING
// ==========================================

function showError(message) {

    $('error').textContent = message;

    $('error').classList.remove('hidden');
}


// ==========================================
// MAIN ANALYSIS REQUEST
// ==========================================

async function analyzeContent() {

    if (isAnalyzing) return;

    $('error').classList.add('hidden');

    const activeMode = mode;

    let endpoint;
    let options;

    // --------------------------------------
    // TEXT ANALYSIS
    // --------------------------------------

    if (activeMode === 'text') {

        const text =
            $('claim').value.trim();

        if (!text) {

            return showError(
                'Enter a claim or article excerpt first.'
            );
        }

        endpoint = '/analyze/text';

        options = {

            method: 'POST',

            headers: {
                'Content-Type': 'application/json'
            },

            body: JSON.stringify({ text })
        };

    // --------------------------------------
    // ARTICLE ANALYSIS
    // --------------------------------------

    } else if (activeMode === 'url') {

        const url =
            $('article-url').value.trim();

        try {

            const u = new URL(url);

            if (
                !['http:', 'https:']
                    .includes(u.protocol)
            ) {

                throw new Error();
            }

        } catch {

            return showError(
                'Enter a valid HTTP or HTTPS article URL.'
            );
        }

        endpoint = '/analyze/url';

        options = {

            method: 'POST',

            headers: {
                'Content-Type': 'application/json'
            },

            body: JSON.stringify({ url })
        };

    // --------------------------------------
    // VIDEO ANALYSIS
    // --------------------------------------

    } else {

        const file =
            $('video-file').files[0];

        if (!file) {

            return showError(
                'Choose a video file first.'
            );
        }

        if (!/\.(mp4|mov|mkv|webm)$/i.test(file.name)) {

            return showError(
                'Choose an MP4, MOV, MKV or WEBM video.'
            );
        }

        if (file.size === 0) {

            return showError(
                'The selected video is empty.'
            );
        }

        if (file.size > MAX_VIDEO_SIZE) {

            return showError(
                'The maximum video size is 100 MB.'
            );
        }

        const form = new FormData();

        form.append('file', file);

        endpoint = '/analyze/video';

        options = {
            method: 'POST',
            body: form
        };
    }

    // --------------------------------------
    // LOADING STATE
    // --------------------------------------

    isAnalyzing = true;

    const btn = $('analyze-btn');

    btn.disabled = true;

    btn.textContent = 'Analyzing content…';

    document.querySelectorAll('.tab')
        .forEach(tab => tab.disabled = true);

    $('video-file').disabled = true;

    setStatus('ANALYZING', 'neutral');

    $('result-placeholder')
        .classList.remove('hidden');

    $('result-body')
        .classList.add('hidden');

    startLoadingTimer(activeMode);

    const requestStart = performance.now();

    // --------------------------------------
    // REQUEST TIMEOUT
    // --------------------------------------

    const controller = new AbortController();

    const timeout = setTimeout(() => {

        controller.abort();

    }, REQUEST_TIMEOUTS[activeMode]);

    options.signal = controller.signal;

    // --------------------------------------
    // SEND REQUEST
    // --------------------------------------

    try {

        const response = await fetch(
            endpoint,
            options
        );

        let data;

        try {

            data = await response.json();

        } catch (error) {

            if (error.name === 'AbortError') {
                throw error;
            }

            throw new Error(
                'The server returned an invalid response.'
            );
        }

        if (!response.ok) {

            throw new Error(

                typeof data.detail === 'string'

                    ? data.detail

                    : 'The server could not complete the analysis.'
            );
        }

        const totalTime =
            (performance.now() - requestStart)
            / 1000;

        stopLoadingTimer();

        render(data, totalTime);

    } catch (error) {

        stopLoadingTimer();

        setStatus('ERROR', 'neutral');

        $('result-body')
            .classList.add('hidden');

        $('result-placeholder')
            .classList.remove('hidden');

        $('result-placeholder').innerHTML = `

            <div class="empty-symbol">!</div>

            <strong>
                Unable to complete analysis
            </strong>

            <p>
                Review the error and try again.
            </p>
        `;

        if (error.name === 'AbortError') {

            showError(

                'The request took too long. ' +

                'The backend may still be processing. ' +

                'Check the server terminal before retrying.'
            );

        } else if (error instanceof TypeError) {

            console.error(error);

            showError(

                'A connection or website processing error occurred. ' +

                'Check that FastAPI is running on port 8000.'
            );

        } else {

            showError(error.message);
        }

    } finally {

        clearTimeout(timeout);

        stopLoadingTimer();

        isAnalyzing = false;

        btn.disabled = false;

        btn.textContent = 'Analyze content ↗';

        $('video-file').disabled = false;

        document.querySelectorAll('.tab')
            .forEach(tab => tab.disabled = false);
    }
}


// ==========================================
// TAB SWITCHING
// ==========================================

document.querySelectorAll('.tab')
    .forEach(button => {

        button.addEventListener('click', () => {

            if (isAnalyzing) return;

            mode = button.dataset.mode;

            document.querySelectorAll('.tab')
                .forEach(tab => {

                    tab.classList.toggle(
                        'active',
                        tab === button
                    );

                    tab.setAttribute(
                        'aria-selected',
                        String(tab === button)
                    );
                });

            ['text', 'url', 'video']
                .forEach(value => {

                    $(value + '-pane')
                        .classList.toggle(
                            'hidden',
                            value !== mode
                        );
                });

            $('error').classList.add('hidden');
        });
    });


// ==========================================
// VIDEO UPLOAD
// ==========================================

const videoInput = $('video-file');

const zone =
    document.querySelector('.upload-zone');


function updateFile(file) {

    if (!file) {

        $('file-label').textContent =
            'MP4, MOV, MKV or WEBM · Up to 100 MB';

        zone.classList.remove('has-file');

        return;
    }

    $('error').classList.add('hidden');

    if (!/\.(mp4|mov|mkv|webm)$/i.test(file.name)) {

        videoInput.value = '';

        updateFile(null);

        return showError(
            'Unsupported video format.'
        );
    }

    if (
        file.size === 0 ||
        file.size > MAX_VIDEO_SIZE
    ) {

        videoInput.value = '';

        updateFile(null);

        return showError(
            'Choose a non-empty video up to 100 MB.'
        );
    }

    $('file-label').textContent =

        `${file.name} · ` +

        `${(file.size / 1024 / 1024).toFixed(1)} MB`;

    zone.classList.add('has-file');
}


videoInput.addEventListener('change', () => {

    updateFile(videoInput.files[0]);

});


// ==========================================
// DRAG AND DROP
// ==========================================

['dragenter', 'dragover']
    .forEach(type => {

        zone.addEventListener(type, e => {

            e.preventDefault();

            if (!isAnalyzing) {

                zone.classList.add('dragging');
            }
        });
    });


['dragleave', 'drop']
    .forEach(type => {

        zone.addEventListener(type, e => {

            e.preventDefault();

            zone.classList.remove('dragging');
        });
    });


zone.addEventListener('drop', e => {

    if (isAnalyzing) return;

    if (e.dataTransfer.files.length) {

        const transfer = new DataTransfer();

        transfer.items.add(
            e.dataTransfer.files[0]
        );

        videoInput.files = transfer.files;

        updateFile(videoInput.files[0]);
    }
});


// ==========================================
// ANALYZE BUTTON
// ==========================================

$('analyze-btn').addEventListener(
    'click',
    analyzeContent
);
