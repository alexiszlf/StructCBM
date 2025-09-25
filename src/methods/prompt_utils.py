import textwrap
DATASET_CONFIGS = {
    "MedicalAbstracts": {'domain': 'medical', 
                         'example_propose_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized academic-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept is useful for identifying this label"
                            },
                            'example_propose_cs_concept': {
                                "name": "abstract name of the concept",
                                "description": "mention of repeated vascular surgery procedures after initial treatment",
                                "explanation": "why this concept helps exclude the contrasting label"
                            }
        },
    "PatentAbstracts": {'domain': 'patent', 
                         'example_propose_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized academic-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept is useful for identifying this label"
                            },
                            'example_propose_cs_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized academic-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept helps exclude the contrasting label"
                            }
        },
    "AGNews": {'domain': 'news', 
                         'example_propose_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized news-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept is useful for identifying this label"
                            },
                            'example_propose_cs_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized news-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept helps exclude the contrasting label"
                            }
        },
    "FinancialQueries": {'domain': 'reddit queries on personal finance', 
                         'example_propose_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized reddit-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept is useful for identifying this label"
                            },
                            'example_propose_cs_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized reddit-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept helps exclude the contrasting label"
                            }
                            },
    "Emotion": {'domain': 'Twitter posts about emotions', 
                         'example_propose_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized reddit-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept is useful for identifying this label"
                            },
                            'example_propose_cs_concept': {
                                "name": "abstract name of the concept",
                                "description": "generalized reddit-style description that includes common semantic cues related to this label",
                                "explanation": "why this concept helps exclude the contrasting label"
                            }
        },
    "SST2": {'domain': 'movie reviews sentiment',
                            'example_propose_concept': {
                                    "name": "abstract name of the concept",
                                    "description": "generalized review-style description that includes common semantic cues related to this label",
                                    "explanation": "why this concept is useful for identifying this label"
                                },
                                'example_propose_cs_concept': {
                                    "name": "abstract name of the concept",
                                    "description": "generalized review-style description that includes common semantic cues related to this label",
                                    "explanation": "why this concept helps exclude the contrasting label"
                                }
            },
             
}
        

def get_prompt_llm_propose_concepts(dataset_name, samples, known_concepts, label):
    """
    LLM 提出当前标签的 1–2 个新概念，用于辅助判断是否属于该标签。
    """

    sample_texts = "\n".join([f"[{i}] {row['text']}" for i, row in samples.iterrows()])
    known_list = "\n".join([f"- {c['name']}: {c['description']}" for c in known_concepts]) or "None"

    prompt = f"""
        You are a {DATASET_CONFIGS[dataset_name]['domain']} reasoning expert. We are developing a concept-based classifier for label: "{label}".

        Below are {len(samples)} samples that are confirmed to belong to label: "{label}":
        {sample_texts}
        
        Your task is to identify 1–2 semantic concepts that help determine whether a new sample should belong to this label.

        We have already identified the following known concepts (please do not repeat these):
        {known_list}
        
        ---
        Propose 1–2 new **high-level concepts** that help identify samples belonging to label "{label}".

        Each concept should:
        - Capture an abstract, broadly applicable semantic pattern commonly observed in this label
        - Be general enough to match varied expressions across samples
        - Avoid overfitting to any single phrase or example

        ⚠️ Important:
        The "description" will later be converted into an embedding for similarity matching.
        Therefore:
        - Write in a clear, professional, academic style
        - Naturally include key semantic cues and related expressions that frequently co-occur with this label
        - Ensure the description is comprehensive enough to cover multiple wording variations

        For each concept, return:
        1. `name`: a short abstract definition of the concept (this will be used as the concept name)
        2. `description`: a generalized statement that can match other samples semantically
        3. `explanation`: reasoning why this concept is useful for classification

        Strictly return a JSON list like this:
        ```json
        [
        {DATASET_CONFIGS[dataset_name]['example_propose_concept']}
        ]
        """

    return prompt

def get_prompt_llm_propose_concepts_with_existing(dataset_name, samples, known_concepts, label, existing_block):
    """
    生成考虑已有概念的概念提议 prompt
    """
    
    sample_blocks = [
        f"[{i}] {row['text'].strip()}" for i, row in samples.iterrows()
    ]
    joined_samples = "\n\n".join(sample_blocks)

    prompt = f"""
You are a clinical reasoning assistant extracting concept factors for medical text classification.

**Task**: Generate 1-2 NEW concepts that help identify texts belonging to label "{label}".

**Context**: We are building a concept-based classifier for medical abstracts. Each concept should capture a key semantic pattern that is characteristic of this label.

---

**Existing concepts already identified for this label**:
{existing_block}

**Sample texts to analyze**:
{joined_samples}

---

**Instructions**:
1. **Avoid duplicating existing concepts** - propose genuinely NEW ideas that complement what we already have
2. **Each new concept should**:
   - Have a clear, distinctive **name** (e.g., "immune system dysfunction")
   - Include a **description** that captures the core meaning in medical language
   - Be **general enough** to match various expressions but **specific enough** to be distinctive
   - Focus on patterns that appear in the samples but aren't covered by existing concepts

3. **Quality over quantity** - propose 1-2 strong concepts rather than many weak ones
4. **Consider the existing concepts** - what important aspects of "{label}" are still missing?

**Output format**:
```json
[
{{
    "name": "concept name",
    "description": "clear description in medical abstract style",
    "explanation": "why this concept is important for {label} and different from existing ones"
}},
{{
    "name": "another concept name", 
    "description": "another clear description",
    "explanation": "another explanation"
}}
]
```

**Focus**: What NEW semantic patterns do you see in these samples that aren't captured by the existing concepts?
"""

    return prompt


def get_prompt_evaluate_concept(dataset_name, concept_name, concept_description, num_samples, joined_samples):
    """
    LLM 评估某个概念是否有助于判断是否属于该标签。
    """

    prompt = f"""
        You are a {DATASET_CONFIGS[dataset_name]['domain']} reasoning expert. 

        We are evaluating the following concept to see whether it applies to a set of samples.

        Concept:
        - Name: "{concept_name}"
        - Description: "{concept_description}"

        ---

        Instructions:

        You will be shown a list of samples (each with an index). For each sample, assess whether it clearly supports, opposes, or is unrelated to this concept.

        Your scoring options:
        - 1 = sample **clearly supports** the concept
        - 0 = sample is **unrelated**
        - -1 = sample **contradicts** or implies the **opposite** of the concept

        For each sample, return:
        - the score (1, 0, or -1)
        - a short explanation

        ⚠️ IMPORTANT: The sample indices range from 0 to {num_samples-1}. Use exactly these indices.

        Respond strictly as a JSON list like this:
        ```json
        [
        {{ "index": 0, "score": 1, "reason": "Mentions difficulty walking, which supports gait instability" }},
        {{ "index": 1, "score": -1, "reason": "Describes normal mobility" }},
        ...
        ]

        Samples:
        {joined_samples}
        """

    return prompt

def get_prompt_propose_cs_concepts(dataset_name, label_i, label_j, existing, examples_text):
    prompt = f"""
        You are a {DATASET_CONFIGS[dataset_name]['domain']} reasoning expert. We are building a concept-based classifier to **support label `{label_i}`** and **reject label `{label_j}`**.
        
        Your task is to discover **exclusive concepts** that help distinguish the target label "{label_i}" from a contrasting label "{label_j}".

        To do this, analyze the examples from both labels provided below.

        You should propose **1–2 concepts** such that:
        - These concepts clearly appear or are implied in samples from label "{label_i}"
        - But they are **strongly absent or even contradictory** in samples from label "{label_j}"
        - If this concept appears in a sample, the sample **should not belong to label "{label_j}"**

        For each concept:
        1. Write a concise **concept definition** (e.g., "bilateral neurological symptoms")
        2. Provide a **generalizable description** for semantic comparison
        3. Justify why this concept excludes label "{label_j}" — using prior knowledge and the examples

        These concepts will be used to **eliminate label `{label_j}`** when the concept is found.

        🧠 Existing concepts already proposed (skip duplicates):  
        {existing}

        📚 Input examples:
        {examples_text}

        📌 For each concept, return a JSON object with:
        - `"name"`: short definition of the concept (e.g., `"surgical reintervention"`)
        - `"description"`: a general description of how this concept appears in text
        - `"explanation"`: why this concept helps distinguish label `{label_i}` from `{label_j}`

        Return a JSON list like:

        ```json
        [
        {
            DATASET_CONFIGS[dataset_name]['example_propose_cs_concept']
        },
        ...
        ]
        """
    return prompt

# TODO: Refine this prompt to generalize to other datasets.
def get_prompt_extract_cn_factors(dataset_name, label, samples, sample_block):
    """
    LLM 提取某个概念在样本中的具体体现（factor）。
    """

    prompt = f"""
    You are given {len(samples)} {DATASET_CONFIGS[dataset_name]['domain']} text samples. All of them belong to the same label: \"{label}\".

    Your task is to identify 3 or more shared semantic concepts (concept definitions) that explain why these samples belong to this label.
    Each concept should:
    - Capture a recurring pattern, symptom, mechanism, or medical theme
    - Be supported by at least half of the samples
    - Be expressed in simple natural language matching the sample style

    For each concept:
    1. Write a short and abstract *definition* of the concept.
    2. Find at least **2 different samples** in the list that support this concept, and quote a short phrase from each.
    3. Finally, write a **refined description** of the concept:
        - It should be **abstract yet precise**, summarizing the core semantic meaning.
        - It must be **general enough to match various surface expressions** (e.g., synonyms, paraphrases, related terms) that convey the same idea.
        - The description should capture **what this concept *means*** rather than how it was phrased in the quote.
        - Use a formal, scientific writing style similar to medical abstracts, but **avoid overly specific phrasing** tied only to the quoted example.

    Respond strictly in the following JSON format:
    [
    {{
        "name": "Definition of the concept",
        "quote": "a quote from one sample",
        "description": "generalized concept phrasing in the style of the samples"
    }},
    ...
    ]

    Here are the samples:
    {sample_block}
    """

    return prompt



def get_prompt_refine_cn_concept(dataset_name, factor_name, original_description, misclassified_block, correct_block, label): 

    prompt = f"""
        You are a {DATASET_CONFIGS[dataset_name]['domain']} expert helping refine **concept descriptions** for a {DATASET_CONFIGS[dataset_name]['domain']} classifier.

        **Context:**
        We have a concept factor "{factor_name}" under label "{label}" with the current description:
        "{original_description}"

        **Problem:**
        Some samples that should match this concept are currently being misclassified (not recognized as belonging to "{label}").

        **Samples that should match this concept but are currently misclassified:**
        {misclassified_block}

        **Samples that correctly match this concept:**
        {correct_block}

        ---

        **Your task:**
        Revise the concept description to make it more likely to match the misclassified samples while still being compatible with the correct samples.

        **Requirements:**
        1. **Focus on the misclassified samples** - what semantic patterns do they share that the current description might be missing?
        2. **Maintain compatibility** with correct samples - don't break what's already working
        3. **Avoid overfitting** - don't use exact phrases from the misclassified samples, but capture their semantic essence
        4. **Keep it general** - the description should work for similar cases beyond these specific examples
        5. **Use medical abstract language** - professional, precise, but not overly technical

        **Output:**
        Generate 5 candidate revised descriptions. Each should be a concise, professional description that better captures the concept while remaining general.

        Return strictly in this JSON format:
        ```json
        {{
            "factor_name": "{factor_name}",
            "original_description": "{original_description}",
            "candidate_descriptions": [
                "candidate description 1",
                "candidate description 2", 
                "candidate description 3",
                "candidate description 4",
                "candidate description 5"
            ]
        }}
        ```
        """
    return prompt


def get_prompt_refine_cs_concepts(dataset_name, label_i, label_j, cs_ij_name, cs_ij_desc, cs_ji_name, cs_ji_desc, error_text, support_sample_texts, exclude_sample_texts, ref_block_i, ref_block_j):
    """
    LLM 帮助细化一对对比概念（Cs），以更好地支持正确分类。
    """
    prompt = f"""
    You are a {DATASET_CONFIGS[dataset_name]['domain']} reasoning assistant helping refine **contrastive concepts (Cs)** for classification.

    A test sample was misclassified:
    - True label: "{label_i}"
    - Predicted label: "{label_j}"

    📝 Misclassified sample:
    {textwrap.indent(error_text.strip(), "  ")}

    ---

    🔹 Candidate concepts involved:

    ✅ Concept from label {label_i} (should support this case):
    - Name: {cs_ij_name}
    - Description: {cs_ij_desc}

    ❌ Concept from label {label_j} (was wrongly matched):
    - Name: {cs_ji_name}
    - Description: {cs_ji_desc}

    ---

    📚 Reference examples to guide generalization:

    ✔️ Supporting examples (true {label_i}, match {cs_ij_name}):
    {textwrap.indent(chr(10).join("- " + s for s in support_sample_texts), "  ") if support_sample_texts else "  (None)"}

    ✖️ Excluding examples (true {label_j}, match {cs_ji_name}):
    {textwrap.indent(chr(10).join("- " + s for s in exclude_sample_texts), "  ") if exclude_sample_texts else "  (None)"}

    ---

    🔎 Important instructions:

    1. We use **sentence embedding similarity** to decide whether a sample matches a concept.  
    - Therefore, revise the description of **{cs_ij_name}** so its embedding is **closer** to the misclassified sample (while still general enough).  
    - Revise the description of **{cs_ji_name}** so its embedding is **further away** from the misclassified sample.  

    2. Use the provided reference examples to keep the revised descriptions **general and robust**.  
    - Do NOT overfit to the exact misclassified sample wording.  
    - The revised description must still work well for the other examples.

    3. Generate **2–3 candidate revised descriptions** for each concept.  
    - We will later select the best candidate.  
    - If a concept already works well, return it with `"candidates": []`.

    ---

    📌 Your output: strictly JSON in this format:

    ```json
    [
    {{
        "type": "revised",
        "name": "{cs_ij_name}",
        "old_description": "{cs_ij_desc}",
        "candidates": ["...", "..."]
    }},
    {{
        "type": "revised",
        "name": "{cs_ji_name}",
        "old_description": "{cs_ji_desc}",
        "candidates": ["...", "..."]
    }}
    ]
    """
    return prompt