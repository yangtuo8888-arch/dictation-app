const express = require('express');
const cors = require('cors');
const multer = require('multer');
const path = require('path');
const fs = require('fs');
const axios = require('axios');
require('dotenv').config();

const app = express();
const PORT = process.env.PORT || 3001;

app.use(cors());
app.use(express.json());
app.use(express.static(path.join(__dirname, 'public')));

// 文件上传配置
const storage = multer.diskStorage({
    destination: (req, file, cb) => {
        const uploadDir = path.join(__dirname, 'uploads');
        if (!fs.existsSync(uploadDir)) fs.mkdirSync(uploadDir, { recursive: true });
        cb(null, uploadDir);
    },
    filename: (req, file, cb) => {
        cb(null, Date.now() + '-' + Math.round(Math.random() * 1E9) + path.extname(file.originalname));
    }
});
const upload = multer({ storage, limits: { fileSize: 5 * 1024 * 1024 } });

// ========== 大模型调用封装 ==========
async function callLLM(prompt, imageBase64 = null, maxTokens = 800) {
    if (process.env.DASHSCOPE_API_KEY) {
        return await callQwen(prompt, imageBase64, maxTokens);
    }
    if (process.env.AI_API_KEY) {
        return await callQwen(prompt, imageBase64, maxTokens);
    }
    if (process.env.OPENAI_API_KEY) {
        return await callGPT(prompt, imageBase64, maxTokens);
    }
    if (process.env.ZHIPU_API_KEY) {
        return await callZhipu(prompt, imageBase64, maxTokens);
    }
    throw new Error('未配置任何大模型API Key');
}

async function callQwen(prompt, imageBase64 = null, maxTokens = 800) {
    const url = 'https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions';
    let messages = [];

    if (imageBase64) {
        messages = [{
            role: 'user',
            content: [
                { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${imageBase64}` } },
                { type: 'text', text: prompt }
            ]
        }];
    } else {
        messages = [{ role: 'user', content: prompt }];
    }

    const payload = {
        model: imageBase64 ? 'qwen-vl-plus' : 'qwen-plus',
        messages: messages,
        max_tokens: maxTokens,
        temperature: 0.7
    };

    const apiKey = process.env.DASHSCOPE_API_KEY || process.env.AI_API_KEY;
    const response = await axios.post(url, payload, {
        headers: {
            'Authorization': `Bearer ${apiKey}`,
            'Content-Type': 'application/json'
        }
    });
    return response.data.choices[0].message.content;
}

async function callGPT(prompt, imageBase64 = null, maxTokens = 800) {
    const url = 'https://api.openai.com/v1/chat/completions';
    let messages = [];

    if (imageBase64) {
        messages = [{
            role: 'user',
            content: [
                { type: 'text', text: prompt },
                { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${imageBase64}`, detail: 'low' } }
            ]
        }];
    } else {
        messages = [{ role: 'user', content: prompt }];
    }

    const payload = {
        model: imageBase64 ? 'gpt-4-vision-preview' : 'gpt-3.5-turbo',
        messages: messages,
        max_tokens: maxTokens,
        temperature: 0.7
    };

    const response = await axios.post(url, payload, {
        headers: {
            'Authorization': `Bearer ${process.env.OPENAI_API_KEY}`,
            'Content-Type': 'application/json'
        }
    });
    return response.data.choices[0].message.content;
}

async function callZhipu(prompt, imageBase64 = null, maxTokens = 800) {
    const url = 'https://open.bigmodel.cn/api/paas/v4/chat/completions';
    let messages = [];

    if (imageBase64) {
        messages = [{
            role: 'user',
            content: [
                { type: 'text', text: prompt },
                { type: 'image_url', image_url: { url: `data:image/jpeg;base64,${imageBase64}` } }
            ]
        }];
    } else {
        messages = [{ role: 'user', content: prompt }];
    }

    const payload = {
        model: imageBase64 ? 'glm-4v' : 'glm-4-flash',
        messages: messages,
        max_tokens: maxTokens,
        temperature: 0.7
    };

    const response = await axios.post(url, payload, {
        headers: {
            'Authorization': `Bearer ${process.env.ZHIPU_API_KEY}`,
            'Content-Type': 'application/json'
        }
    });
    return response.data.choices[0].message.content;
}

// ========== OCR识别 ==========
app.post('/api/ocr', upload.single('image'), async (req, res) => {
    let imagePath = null;
    try {
        if (!req.file) return res.status(400).json({ success: false, error: '请上传图片' });

        imagePath = req.file.path;
        const imageBase64 = fs.readFileSync(imagePath).toString('base64');
        const language = req.body.language || 'auto';
        const mode = req.body.mode || 'word'; // 'word' 或 'sentence'

        let prompt;
        if (mode === 'sentence') {
            // 句子模式：提取完整句子
            if (language === 'english') {
                prompt = 'Identify all English sentences in this image. Return each complete sentence on its own line, preserving the original text exactly. Order them as they appear (left to right, top to bottom). No numbering, no explanation. Example: "Pay by cash, credit card or check."';
            } else {
                prompt = '请识别这张图片中的所有中文句子。每行返回一个完整句子，保持原文不变。按图片中从左到右、从上到下的顺序排列。不要有序号、不要有说明。例如：冬天来了，春天还会远吗？';
            }
        } else {
            // 词语模式（原逻辑）
            prompt = language === 'english'
                ? 'Please identify all English words in this image. Return only the words, one per line, in the same order as they appear in the image (left to right, top to bottom). No numbering, no explanation.'
                : '请识别这张图片中的所有中文词语。只返回词语列表，每行一个词语，按图片中从左到右、从上到下的顺序排列。不要有序号、不要有说明。';
        }

        const content = await callLLM(prompt, imageBase64);
        const lines = content.split('\n')
            .map(line => line.trim())
            .filter(line => line.length > 0 && !line.includes('图片') && !line.includes('识别') && !line.match(/^\d/));

        fs.unlinkSync(imagePath);
        res.json({ success: true, words: lines, count: lines.length });

    } catch (error) {
        if (imagePath && fs.existsSync(imagePath)) fs.unlinkSync(imagePath);
        res.status(500).json({ success: false, error: error.message });
    }
});

// ========== 年级词库生成 ==========
app.post('/api/generate-words', async (req, res) => {
    try {
        const { language, grade } = req.body;

        const gradeNames = {
            'grade1': '小学一年级', 'grade2': '小学二年级', 'grade3': '小学三年级',
            'grade4': '小学四年级', 'grade5': '小学五年级', 'grade6': '小学六年级',
            'middle': '初中'
        };

        const gradeChinese = gradeNames[grade] || grade;

        let prompt = '';
        if (language === 'english') {
            prompt = `请生成适合${gradeChinese}学生学习的20个常用英语单词。要求：单词难度符合该年级水平，包含名词、动词、形容词，每个单词单独一行，只输出单词不要序号和解释。单词全部小写。`;
        } else {
            prompt = `请生成适合${gradeChinese}学生学习的20个常用中文词语。要求：词语难度符合该年级水平，包含二字词、三字词、四字词，每个词语单独一行，只输出词语不要序号、拼音和解释。`;
        }

        const content = await callLLM(prompt);
        const words = content.split('\n')
            .map(line => line.trim())
            .filter(line => line.length > 0 && !line.match(/^\d+[\.、)]/))
            .slice(0, 20);

        res.json({ success: true, words: words, count: words.length });

    } catch (error) {
        res.status(500).json({ success: false, error: error.message });
    }
});

// ========== 批改听写 ==========
app.post('/api/check', upload.single('image'), async (req, res) => {
    let imagePath = null;
    try {
        if (!req.file) return res.status(400).json({ success: false, error: '请上传听写图片' });

        const standardWords = req.body.standard_words;
        if (!standardWords) return res.status(400).json({ success: false, error: '缺少标准词语列表' });

        const words = JSON.parse(standardWords);
        if (!Array.isArray(words) || words.length === 0) {
            return res.status(400).json({ success: false, error: '标准词语列表为空' });
        }

        imagePath = req.file.path;
        const imageBase64 = fs.readFileSync(imagePath).toString('base64');
        const language = req.body.language || 'chinese';

        const wordList = words.map(w => w.text || w).join('、');
        const langHint = language === 'english' ? 'This is an English dictation.' : '这是中文听写作业。';

        const prompt = `${langHint}
标准答案是以下词语：${wordList}

这是一份学生的听写作业照片，请批改。

【重要】判断标准：
- 学生写的字和标准答案完全一样（即使字迹潦草但能辨认出是正确的），就是"正确"
- 允许合理的书写差异：中文允许笔画略有差异、英文允许大小写、字母略有倾斜
- 只有当学生写的明显不是那个词（写错字、漏字、多字、拼音错误）时，才算"错误"
- 如果看不清某个字，优先判断为正确，不要因为看不清就判错

请先识别图片中每个词语，再逐一和标准答案对比，只记录真正写错的。

严格按以下JSON格式返回，不要有任何其他文字：
{
  "total": ${words.length},
  "correct": 正确数量,
  "wrong": 错误数量,
  "errors": [
    {"word": "标准词语", "student_wrote": "学生实际写的（看不清写看不清）", "error_type": "错字/漏写/多写/拼写错误"}
  ]
}
如果全部正确，errors返回空数组，wrong为0。只返回纯JSON，不要markdown代码块。`;

        const content = await callLLM(prompt, imageBase64);

        // 清理可能包含的 markdown 代码块标记
        let jsonStr = content.trim();
        jsonStr = jsonStr.replace(/^```json?\s*/i, '').replace(/\s*```$/i, '');

        let result;
        try {
            result = JSON.parse(jsonStr);
        } catch (e) {
            const match = jsonStr.match(/\{[\s\S]*\}/);
            if (match) {
                result = JSON.parse(match[0]);
            } else {
                return res.json({ success: true, total: words.length, correct: 0, wrong: words.length, errors: words.map(w => ({ word: w.text || w, student_wrote: '解析失败', type: '解析失败' })), raw: content });
            }
        }

        const errors = (result.errors || []).filter(e => {
            // 过滤掉 AI 误判为错误的正确项
            if (!e) return false;
            const type = (e.type || e.error_type || '').trim();
            const studentWrote = (e.student_wrote || '').trim();
            const word = (e.word || '').trim();
            // 明确表示正确的，剔除
            if (type === '正确' || type === 'correct' || type === '无错误') return false;
            // student_wrote 和标准答案一模一样的，也剔除
            if (studentWrote && word && studentWrote === word) return false;
            return true;
        });

        const wrongCount = errors.length;
        const correctCount = words.length - wrongCount;

        fs.unlinkSync(imagePath);
        res.json({
            success: true,
            total: words.length,
            correct: correctCount,
            wrong: wrongCount,
            errors: errors
        });

    } catch (error) {
        if (imagePath && fs.existsSync(imagePath)) fs.unlinkSync(imagePath);
        res.status(500).json({ success: false, error: error.message });
    }
});

// ========== 自然拼读解析 ==========
app.post('/api/phonics', express.json(), async (req, res) => {
    try {
        const { word } = req.body;
        if (!word || word.trim().length === 0) {
            return res.json({ success: false, error: '缺少单词参数' });
        }

        const prompt = `为单词 "${word}" 生成自然拼读解析。

【重要规则】
1. speech_text 必须使用纯英文字母（a-z），不可出现 /æ/ /ʌ/ /θ/ /ʃ/ /ˈ/ 等任何特殊音标符号
2. sound 字段描述发音时用单词举例代替音标，如 "short a" "long e" "k sound" 等
3. speech_text 格式：单词名后跟字母读法，如 "Apple: a says short a, p says p, l says l."

返回JSON（不要代码块，不要其他文字）：
{
  "word": "${word}",
  "syllables": "如 ap-ple",
  "phonetic": "可包含IPA音标",
  "speech_text": "纯英文简短发音，不可有任何IPA符号",
  "breakdown": [
    {"letters": "字母", "sound": "用单词描述的发音，如 short a", "rule": "发音规则"}
  ]
}`;

        const content = await callLLM(prompt, null, 600);
        let jsonStr = content.trim();
        jsonStr = jsonStr.replace(/^```json?\s*/i, '').replace(/\s*```$/i, '');

        let result;
        try {
            result = JSON.parse(jsonStr);
        } catch (e) {
            const match = jsonStr.match(/\{[\s\S]*\}/);
            if (match) {
                result = JSON.parse(match[0]);
            } else {
                // 备选返回
                result = {
                    word: word,
                    syllables: '',
                    phonemes: '',
                    rules: '',
                    speech_text: `单词 ${word}，可直接用自然拼读法拼读。`
                };
            }
        }

        res.json({ success: true, ...result });
    } catch (error) {
        res.json({ success: false, error: error.message });
    }
});

app.get('/api/health', (req, res) => {
    res.json({ status: 'ok', message: '听写神器后端运行中' });
});

app.listen(PORT, () => {
    console.log(`✅ 听写神器后端已启动: http://localhost:${PORT}`);
});
