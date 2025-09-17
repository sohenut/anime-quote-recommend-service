// ✨ --- 핵심 변경점: 외부 파일에서 데이터 가져오기 --- ✨
import { quotes } from './data.js';
import { pipeline, cos_sim } from 'https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.1';

// 거대했던 명대사 배열이 사라지고 코드가 훨씬 깔끔해졌습니다.

// HTML 요소 가져오기 (이전과 동일)
const getQuoteBtn = document.getElementById('get-quote-btn');
const buttonText = document.getElementById('button-text');
const loadingSpinner = document.getElementById('loading-spinner');
const quoteResultDiv = document.getElementById('quote-result');
const quoteTextP = document.getElementById('quote-text');
const quoteSourceCite = document.getElementById('quote-source');
const userInput = document.getElementById('user-input');
const loginBtn = document.getElementById('login-btn');
const loadingContainer = document.getElementById('loading-container');
const progressBar = document.getElementById('progress-bar');
const progressText = document.getElementById('progress-text');

let extractor;
let uniqueTags = [];
let tagEmbeddings;
let isModelReady = false;

// Progress Bar 업데이트 함수 (이전과 동일)
function onProgress(progress) {
    if (progress.status === 'progress' && typeof progress.progress === 'number') {
        const percentage = progress.progress.toFixed(2);
        progressBar.style.width = `${percentage}%`;
        progressText.textContent = `AI 모델 파일(${progress.file})을 ${percentage}% 로딩했어요...`;
    } else if (progress.status === 'done') {
        progressText.textContent = `'${progress.file}' 파일 로딩 완료! 다음 파일을 준비 중입니다...`;
    }
}

async function setupModel() {
    try {
        getQuoteBtn.disabled = true;
        loadingContainer.classList.remove('hidden');
        extractor = await pipeline('feature-extraction', 'Xenova/multilingual-e5-large', { progress_callback: onProgress });
        
        progressText.textContent = '명대사 주제(태그)의 의미를 분석하는 중...';
        progressBar.style.width = '100%';

        const allTags = quotes.flatMap(q => q.tags);
        uniqueTags = [...new Set(allTags)];
        tagEmbeddings = await extractor(uniqueTags, { pooling: 'mean', normalize: true });

        isModelReady = true;
        getQuoteBtn.disabled = false;
        loadingContainer.classList.add('hidden');
        console.log("✅ 하이브리드 검색 엔진 준비 완료!");
    } catch (error) {
        console.error("모델 로딩 중 오류 발생:", error);
        progressText.textContent = '오류: AI 모델을 불러오지 못했습니다.';
    }
}

getQuoteBtn.addEventListener('click', async () => {
    if (!isModelReady) return;

    const query = userInput.value.trim();
    if (query === "") {
        const randomIndex = Math.floor(Math.random() * quotes.length);
        displayQuote(quotes[randomIndex]);
        return;
    }

    buttonText.classList.add('hidden');
    loadingSpinner.classList.remove('hidden');
    getQuoteBtn.disabled = true;

    try {
        const queryEmbedding = await extractor(query, { pooling: 'mean', normalize: true });
        
        const queryVec = queryEmbedding.data;
        const tagMatrix = tagEmbeddings.data;
        const numTags = uniqueTags.length;
        const embeddingDim = tagMatrix.length / numTags;

        const similarities = [];
        for (let i = 0; i < numTags; i++) {
            const startIndex = i * embeddingDim;
            const endIndex = startIndex + embeddingDim;
            const tagVec = tagMatrix.slice(startIndex, endIndex);
            const score = cos_sim(queryVec, tagVec);
            similarities.push(score);
        }
        
        console.log("--- 🤖 AI 두뇌 분석 시작 ---");
        console.log(`사용자 입력: "${query}"`);
        console.log("각 주제(태그)에 대한 AI의 연관성 점수표:");
        const scores = uniqueTags.map((tag, i) => ({ tag: tag, score: similarities[i].toFixed(4) }));
        scores.sort((a, b) => b.score - a.score);
        console.table(scores);

        let bestMatch = { index: -1, score: -1 };
        for (let i = 0; i < similarities.length; i++) {
            if (similarities[i] > bestMatch.score) {
                bestMatch = { index: i, score: similarities[i] };
            }
        }
        
        const bestMatchingTag = uniqueTags[bestMatch.index];
        const bestScore = bestMatch.score;
        const threshold = 0.4; // 적절히 조절된 기준 점수

        console.log(`AI의 최종 선택: '${bestMatchingTag}' (점수: ${bestScore.toFixed(4)})`);
        console.log(`합격 기준 점수: ${threshold}`);

        if (bestMatch.index !== -1 && bestScore > threshold) {
            console.log(`%c✅ 합격: 최고 점수가 기준 점수보다 높으므로, 결과를 표시합니다.`, "color: green; font-weight: bold;");
            
            const candidateQuotes = quotes.filter(q => q.tags.includes(bestMatchingTag));
            console.log(`'${bestMatchingTag}' 태그를 가진 명대사 후보들:`, candidateQuotes.map(q=>q.quote));
            
            const randomIndex = Math.floor(Math.random() * candidateQuotes.length);
            displayQuote(candidateQuotes[randomIndex]);
        } else {
            console.log(`%c❌ 불합격: 최고 점수가 기준 점수보다 낮으므로, '결과 없음'을 표시합니다.`, "color: red; font-weight: bold;");
            displayNotFound();
        }
        console.log("--- 🤖 AI 두뇌 분석 종료 ---");

    } catch (error) {
        console.error("검색 중 오류 발생:", error);
        displayNotFound();
    } finally {
        buttonText.classList.remove('hidden');
        loadingSpinner.classList.add('hidden');
        getQuoteBtn.disabled = false;
    }
});

function displayQuote(quoteObject) {
    quoteTextP.textContent = `"${quoteObject.quote}"`;
    quoteSourceCite.innerHTML = `- ${quoteObject.character}, &lt;${quoteObject.anime}&gt;`;
    quoteResultDiv.classList.remove('hidden');
}

function displayNotFound() {
    quoteTextP.textContent = "아쉽지만, 어울리는 명대사를 찾지 못했어요. 😢";
    quoteSourceCite.textContent = "다른 표현으로 다시 이야기해주시겠어요?";
    quoteResultDiv.classList.remove('hidden');
}

loginBtn.addEventListener('click', () => {
    console.log("로그인 버튼 클릭됨!");
});

setupModel();

