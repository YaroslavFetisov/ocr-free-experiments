# Експериментальне дослідження: Метод навчання OCR-free моделі для аналізу мультимодальних документів

> **Спеціальність:** 122 «Комп'ютерні науки»  
> **Здобувач:** Ярослав Фетісов (група КІ-51мп)  
> **Науковий керівник:** ст. викладач Шаповал Наталія  
> **Затверджена тема:** *«Метод навчання OCR-free моделі для аналізу мультимодальних документів»* (*Training Method of OCR-free Model for Multimodal Document Analysis*)

---

## 1. Концептуальна суть теми: Чим є наше дослідження

### 1.1 Проблема класичного підходу (Cascade OCR + NLP)
Традиційний аналіз візуально насичених документів (Visually-Rich Document Understanding, VRDU) спирається на двоетапну каскадну схему:
1. **Етап OCR (Optical Character Recognition):** оптичний рушій (Tesseract, PaddleOCR, EasyOCR) детектує та розпізнає символи/слова, генеруючи неструктурований текст із 2D-координатами bounding box.
2. **Етап NLP/IE (Information Extraction):** мовна або multimodal модель (BERT, RoBERTa, LayoutLMv1-v3) класифікує сутності та зв'язки.

**Критична вразливість каскаду:** Помилки OCR є фатальними для всього пайплайну. Якщо документ має дефекти сканування (розмиття, низький контраст, відблиски, геометричні спотворення, зминання паперу), OCR-рушій втрачає ключові токени або плутає порядок слів. NLP-модель на другому етапі отримує спотворений контекст і генерує хибний результат (явище *error accumulation*).

```mermaid
flowchart LR
    subgraph Cascade["Класичний каскадний підхід (Вразливий до артефактів)"]
        A[Зображення документа] -->|Помилки розпізнавання| B[OCR рушій]
        B -->|Спотворений текст + BBoxes| C[NLP модель]
        C --> D[Помилковий JSON]
    end
```

### 1.2 Запропонована парадигма (End-to-End OCR-free VLM)
Замість двоетапного каскаду пропонується **пряме перетворення «Зображення $\to$ Структурований JSON»** за допомогою сучасних Vision-Language Models (VLM). Модель сприймає скан як цілісне візуальне поле (подібно до людського зору) та автономно виділяє семантичні сутності та зв'язки без проміжної генерації сирого тексту.

```mermaid
flowchart LR
    subgraph OCRFree["Запропонований OCR-free метод (Стійкий до спотворень)"]
        A2[Зображення документа зі спотвореннями] --> B2["VLM (Vision Tower + Modal Projector / Adapter + LLM Decoder)"]
        B2 --> C2[Валідний структурований JSON]
    end
```

---

## 2. Науковий апарат дослідження

* **Об'єкт дослідження:** процес вилучення структурованої інформації та семантичного аналізу мультимодальних документів із візуальними артефактами та складною просторовою структурою.
* **Предмет дослідження:** методи, алгоритмічні схеми донавчання та функції втрат для легковагових Vision-Language моделей в умовах відсутності проміжного OCR-шару (OCR-free).
* **Мета дослідження:** підвищення точності та стійкості (robustness) вилучення структурованих даних (формат JSON) зі сканованих документів реальної якості (зім'ятість, дефокус, шум, спотворення геометрії) шляхом розробки методу цільової адаптації міжмодальної уваги та спеціалізованої геометрично-чутливої регуляризації.

### 2.1 Формальні наукові гіпотези (Scientific Hypotheses)

* **Головна гіпотеза ($H_1$):**  
  Якщо у процесі донавчання OCR-free VLM адаптувати параметри міжмодального проектора ($\Theta_{\text{merger}}$) у поєднанні з геометрично-орієнтованою регуляризацією ($\mathcal{L}_{\text{geo}}$), то індекс збереження стійкості ($\text{RDI}_{L_3}$) на деформованих зразках датасету SROIE буде статистично значуще ($p < 0.01$) принаймні на **10–15 відсоткових пунктів вищим** порівняно зі стандартним LoRA-донавчанням виключно мовного декодера при контрольованому суб-відсотковому бюджеті параметрів адаптації ($|\Theta_{\text{adapt}}| < 1\%$ від загального обсягу ваг моделі).

* **Допоміжна гіпотеза ($H_2$):**  
  Впровадження геометричної функції втрат $\mathcal{L}_{\text{geo}}$ забезпечує статистично значуще ($p < 0.01$) зростання структурної точності (Tree Edit Distance, $\text{TED}$) на багатоколонкових документах (FUNSD) за рахунок придушення просторового дрейфу та галюцинацій макета.
* **Нульова гіпотеза ($H_0$, яку спростовуємо):**  
  Стандартне LoRA-донавчання мовного декодера без адаптації міжмодального проектора та без геометричної регуляризації забезпечує таку ж стійкість до артефактів сканування, як і запропонований метод.


---

### 2.2 Наукова новизна та порівняння з аналогами

| Аспект порівняння | Standard LoRA | DocXAR-LoRA (2025/2026) | **Запропонований метод (Ours)** |
|---|---|---|---|
| **Тип архітектури** | LLM / VLM загального призначення | LayoutLMv3 (OCR-based) | **OCR-free VLM (Qwen2-VL / Llama-3.2)** |
| **Простір параметрів $\Theta_{\text{adapt}}$** | Лише шари $W_q, W_v$ мовного декодера | Cross-Attention «Запит $\leftrightarrow$ Текст» | **$\Theta_{\text{merger}} \cup \Theta_{\text{attn}} \cup \Theta_{\text{mlp}}$ (Міжмодальний міст + LLM)** |
| **Функція оптимізації** | $\mathcal{L}_{\text{NLL}}$ (Cross-Entropy) | $\mathcal{L}_{\text{NLL}} + \mathcal{L}_{\text{task}}$ | **$\mathcal{L}_{\text{NLL}} + \lambda(e) \cdot \mathcal{L}_{\text{geo}}$ (з динамічним warmup)** |
| **Геометричний контроль** | Відсутній (1D послідовність) | OCR 2D-координати токенів | **2D Grounding BBox / Topological Penalty** |
| **Оцінка стійкості** | Відсутня (тільки чисті дані) | Відсутня | **Контрольована шкала деградації $L_0 \dots L_5$** |

---

## 3. Математична постановка та архітектура методу

```mermaid
graph TD
    subgraph Input["1. Вхідні дані"]
        Img["Вхідний скан I ∈ R^{H x W x C}"]
        Prompt["Системний промпт P (Схема JSON)"]
    end

    subgraph VisionTower["2. Візуальний енкодер (Frozen)"]
        Img --> DynamicRes["Dynamic Resolution Patchification"]
        DynamicRes --> ViT["Vision Transformer (e.g. Qwen2-VL ViT / SigLIP)"]
        ViT --> VisualTokens["Візуальні токени V ∈ R^{N_v x D_v}"]
    end

    subgraph Adapter["3. Цільовий простір адаптації Θ_adapt"]
        VisualTokens --> ModProj["Modal Projector (visual.merger + Δθ_merger)"]
        ModProj --> AlignedTokens["Вирівняні мультимодальні токени H_v (3D M-RoPE)"]
    end

    subgraph Decoder["4. Мовний декодер із LoRA-адаптацією"]
        Prompt --> TextTokens["Текстові токени H_t"]
        AlignedTokens --> LLM["LLM Decoder (Δθ_attn, Δθ_mlp)"]
        TextTokens --> LLM
        LLM --> OutJSON["Структурований JSON + Координати (y_pred, B_pred)"]
    end

    subgraph LossModule["5. Комбінована функція втрат"]
        OutJSON --> NLL["Cross-Entropy Loss (L_NLL)"]
        OutJSON --> GeoLoss["Geometry-Aware Loss (L_geo)"]
        NLL --> TotalLoss["L_total = L_NLL + λ(e) * L_geo"]
        GeoLoss --> TotalLoss
    end
```

### 3.1 Формалізація параметричного простору адаптації $\Theta_{\text{adapt}}$
Нехай $\theta_0$ — повний набір фіксованих ваг попередньо навченої VLM. Простір адаптації визначається як:
$$\Theta_{\text{adapt}} = \Theta_{\text{merger}} \cup \Theta_{\text{attn}} \cup \Theta_{\text{mlp}}$$
де:
* $\Theta_{\text{merger}}$ — параметри лінійних проекцій міжмодального проектора (`visual.merger.mlp.0`, `visual.merger.mlp.2`), що стискають та вирівнюють 2D-патчі;
* $\Theta_{\text{attn}}$ — проекційні матриці $W_q, W_k, W_v, W_o$ шарів уваги мовного декодера;
* $\Theta_{\text{mlp}}$ — ваги $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ шарів прямого поширення (FFN).

Для кожного шару $W \in \Theta_{\text{adapt}}$ застосовується низькорангова модифікація:
$$W_{\text{eff}} = W_0 + \frac{\alpha}{r} A B, \quad A \in \mathbb{R}^{d_{\text{in}} \times r}, \; B \in \mathbb{R}^{r \times d_{\text{out}}}, \; r \ll \min(d_{\text{in}}, d_{\text{out}})$$

---

### 3.2 Комбінована функція втрат (Geometry-Aware Loss)
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{NLL}} + \lambda(e) \cdot \mathcal{L}_{\text{geo}}$$
де:
1. **Текстовий лос:** $\mathcal{L}_{\text{NLL}} = -\sum_{t=1}^{T} \log P(y_t \mid y_{<t}, I)$ — авторегресійна крос-ентропія генерації JSON-токенів.
2. **Геометричний лос:**  
   * *Основний варіант (Grounding BBox):* $\mathcal{L}_{\text{geo}} = \mathcal{L}_{\text{GIoU}}(B_{\text{pred}}, B_{\text{gt}}) + \mu \cdot \|B_{\text{pred}} - B_{\text{gt}}\|_1$ у системі координат $[0, 1000)$.
   * *Досліджуваний варіант (Topological Order Penalty):* штраф за порушення вертикального порядку слідування полів у складних формах.
3. **Графік динамічного розігріву (Loss Warmup):**
   $$\lambda(e) = \lambda_{\max} \cdot \min\left(1, \frac{e}{e_{\text{warmup}}}\right), \quad \lambda_{\max} = 0.1, \; e_{\text{warmup}} = 2$$

---

### 3.3 Алгоритмічна специфікація методу (Algorithm 1)

```text
Algorithm 1: Targeted Cross-Modal Fine-Tuning for OCR-free Document AI
─────────────────────────────────────────────────────────────────────────────
Input:
  D_train = {(I_i, y_i^gt, B_i^gt)}   -- Навчальна вибірка пар (зображення, JSON, bboxes)
  θ₀                                   -- Заморожені ваги базової VLM (Qwen2-VL / Llama-3.2)
  Θ_adapt                              -- Цільовий простір (visual.merger + attention + mlp)
  r = 16, α = 32, p_drop = 0.05        -- Гіперпараметри LoRA
  λ_max = 0.1, e_warmup = 2, μ = 1.0   -- Параметри Geometry-Aware Loss
  N_epochs, lr, batch_size             -- Параметри оптимізатора

Output:
  Δθ_adapt                             -- Оптимізовані матриці низькорангових адаптерів

1:  Ініціалізувати LoRA-матриці: A ~ N(0, σ²), B = 0 для всіх модулів у Θ_adapt
2:  Зафіксувати базові ваги: requires_grad(θ₀) ← False
3:  for epoch e = 1 to N_epochs do
4:      λ(e) ← λ_max * min(1.0, e / e_warmup)
5:      for batch (I, y_gt, B_gt) in DataLoader(D_train, batch_size) do
6:          // 1. Прямий прохід через візуальний енкодер та проектор:
7:          V ← VisionTransformer(I)
8:          H_v ← (visual.merger + Δθ_merger)(V)
9:          
10:         // 2. Авторегресивний декодинг у мовному просторі:
11:         (y_pred, B_pred) ← LLMDecoder(H_v, Prompt, Δθ_attn, Δθ_mlp)
12:         
13:         // 3. Обчислення комбінованого лосу:
14:         L_NLL ← CrossEntropy(y_pred, y_gt)
15:         L_geo ← GIoU(B_pred, B_gt) + μ * SmoothL1(B_pred, B_gt)
16:         L_total ← L_NLL + λ(e) * L_geo
17:         
18:         // 4. Оновлення адаптерів (тільки параметрів із Θ_adapt):
19:         Δθ_adapt ← Δθ_adapt - lr * ∇_{Δθ_adapt}(L_total)
20:     end for
21: end for
22: return Δθ_adapt
```

---

## 4. Експериментальна база та конвеєр стрес-тестування

### 4.1 Датасети
| Датасет | Тип документів | Цільова задача | Кількість зразків | Роль у дослідженні |
|---|---|---|---|---|
| **SROIE** (Task 3) | Торгові квитанції, чеки | Вилучення 4 полів: `company`, `date`, `address`, `total` | 626 train / 347 test | Основний бенчмарк для замірів стійкості |
| **FUNSD** | Форми, бланки, анкети | Вилучення зв'язків «питання $\to$ відповідь» | 149 train / 50 test | Тестування просторової топології |
| **WildReceipt** / **CORD** | Реальні фотографії на телефон | Вилучення ієрархічних сутностей | Тестові вибірки | In-the-wild валідація у польових умовах |

### 4.2 Контрольована шкала синтетичних деградацій ($L_0 \dots L_5$)
* **$L_0$ (Clean Baseline):** Оригінальні незмінені скани.
* **$L_1$ (Slight Perturbation):** Нахил камери ($\pm 3^\circ$) + Gaussian Blur ($\sigma=3$).
* **$L_2$ (Optical Blur):** Motion Blur ($7\text{ px}$) + Defocus ($r=4$).
* **$L_3$ (Geometric Crumple):** Нелінійне зминання паперу (Elastic Distortion $\alpha=35$) + Perspective Warp.
* **$L_4$ (Photometric Fading):** Зниження контрасту на 40% + нерівномірні тіні.
* **$L_5$ (Combined Severe):** Elastic Distortion + Defocus Blur + Gaussian Noise + Shadow.

> 📊 **Обсяг тестового бенчмарку `SROIE-Robustness-Benchmark`:**  
> $347 \text{ (оригінальних } L_0\text{)} + 347 \times 5 \text{ (спотворених } L_1 \dots L_5\text{)} = \mathbf{2082 \text{ тестових зображення}}$ (офіційний очищений тестовий спліт ICDAR 2019).

---

## 5. Двоетапна стратегія досліджень (Research Strategy)

Щоб оптимізувати обчислювальні ресурси та емпірично перевірити всі компоненти, дослідження розділене на дві фази:

```mermaid
graph LR
    Phase1["Фаза 1: Дослідницький скринінг (Exploratory Phase)<br/>• Порівняння Qwen2-VL vs Llama-3.2 на пілоті<br/>• Порівняння BBox GIoU vs Topological Loss"] --> Select["Вибір оптимальної конфігурації"]
    Select --> Phase2["Фаза 2: Повне масштабування (Confirmatory Benchmark)<br/>• 6 моделей матриці абляцій<br/>• Повний бенчмарк 2082 зображення L0-L5<br/>• Фінальні криві стійкості RDI"]
```

### Матриця моделей та конфігурацій:
| № | Конфігурація | Архітектура | Адаптація $\Theta_{\text{adapt}}$ | Функція втрат | Призначення |
|---|---|---|---|---|---|
| **1** | Baseline 1 (Каскад) | **Cascade-EasyOCR-RuleBased** (EasyOCR + Rule-based IE) | Стандартний двокроковий пайплайн | Стандартна | Еталон традиційного підходу (error propagation) |
| **2** | Baseline 2 (Історичний E2E) | **Donut-base-sroie** (`philschmid/donut-base-sroie`) | Pre-trained / Fine-Tuned SROIE | Cross-Entropy | Історичний бейзлайн OCR-free (Swin-B + mBART) |
| **3** | Baseline 3 (VLM Standard) | **Qwen2-VL-2B-Instruct** (`qwen2_vl_standard_lora`) | LoRA тільки на LLM ($W_q, W_v, W_k, W_o$) | $\mathcal{L}_{\text{NLL}}$ | Базовий сучасний рівень VLM (6 епох) |
| **4** | Ablation A | **Qwen2-VL-2B-CrossModalLoRA** | **Цільова $\Theta_{\text{merger}} \cup \Theta_{\text{LLM}}$** | $\mathcal{L}_{\text{NLL}}$ | Оцінка вкладу адаптера проектора |
| **5** | Ablation B | **Qwen2-VL-2B-GeoLoss** | LoRA тільки на LLM | **$\mathcal{L}_{\text{NLL}} + \lambda\mathcal{L}_{\text{geo}}$** | Оцінка вкладу Geometry Loss |
| **6** | **FULL METHOD (Ours)** | **Qwen2-VL-2B-FullMethod-GeoLoss** | **Цільова $\Theta_{\text{merger}} \cup \Theta_{\text{LLM}} \cup \text{BBoxHead}$** | **$\mathcal{L}_{\text{NLL}} + \lambda(e)\mathcal{L}_{\text{geo}}$** | **Повний запропонований метод (6 епох)** |


---

## 6. Метрики оцінки якості

1. **Entity F1-Score (Macro / Micro):** Гармонійне середнє точності (Precision) та повноти (Recall) вилучених пар «ключ-значення».
2. **Tree Edit Distance (TED) Score:** Оцінка ідентичності структури згенерованого JSON до еталону:
   $$\text{TED\_Score} = 1 - \frac{\text{TreeEditDistance}(T_{\text{pred}}, T_{\text{gt}})}{\max(|T_{\text{pred}}|, |T_{\text{gt}}|)}$$
3. **Average Normalized Levenshtein Similarity (ANLS):** Посимвольна точність вилучених текстових значень.
4. **Robustness Degradation Index (RDI):** Ключова метрика стійкості, що показує збереження якості на рівні деградації $L_k$:
   $$\text{RDI}(L_k) = \frac{\text{Entity\_F1}(L_k)}{\text{Entity\_F1}(L_0)} \times 100\%$$

---

## 7. Структура робочої директорії `experiments/`

```text
experiments/
├── README.md                      # Наукова специфікація та математичний опис методу
├── ROADMAP.md                     # Повний покроковий роадмап дослідження (Етапи 0–6)
├── METHOD_DEFINITION_AUDIT.md     # Академічний аудит критеріїв методу та протокол перевірки
├── configs/                       # Конфігурації гіперпараметрів тренування
│   └── base_training.yaml         # Базовий конфіг (Qwen2-VL, QLoRA 4-bit, target_modules)
├── src/                           # Модульний вихідний код фреймворку
│   ├── data/                      # Даталоадери SROIE, FUNSD, WildReceipt
│   ├── augmentations/             # Генератор деградацій L0-L5 (Albumentations)
│   ├── models/                    # Qwen2-VL обгортки та кастомні LoRA адаптери
│   ├── losses/                    # GeometryAwareLoss (NLL + GIoU + L1 + Warmup)
│   └── evaluation/                # Розрахунок метрик F1, TED, ANLS, RDI
├── notebooks/                     # Ноутбуки для швидких тестів у Colab / Kaggle
└── results/                       # Чекпоїнти, логи тренування та фінальні графіки
```
