#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install rouge-score')


# In[2]:


from rouge_score import rouge_scorer

# Example: replace with your own values
human_answer = """Genetics, nutrition, hormonal state, stress and environmental variables such as temperature, pollution, humidity, and sun exposure, can cause acne. Due to these exposome factors, the pathogenesis of acne inludes: increased sebum production, hyperkeratinization abnormalities of the pilosebaceous follicles, the hyperproliferation of propionibacterium acnes, inflammatory acne, and DNA methylation.  """
rag_answer = """The main causes of acne are excessive sebum production, hyperkeratinization of pilosebaceous follicles, bacterial colonization of sebaceous follicles with C. acnes, and inflammation. The interplay of these factors is complex and multifactorial, with genetic and environmental influences contributing to the development and severity of the condition."""

# Initialise ROUGE scorer
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)

# Compute scores
scores = scorer.score(human_answer, rag_answer)

# Display results
for metric, score in scores.items():
    print(f"{metric}: Precision={score.precision:.3f}, Recall={score.recall:.3f}, F1={score.fmeasure:.3f}")


# In[3]:


get_ipython().system('pip install bert-score')


# In[41]:


from bert_score import score

# Example answers
human_answer = """
Preventing the reccurence of acne involves maintaing a consistent, long-term skincare routine tailored to acne type and triggers. 

Daily use of gentle, non-comedogenic cleansers, moisturisers, and broad-spectrum sunscreens (minimum of SPF 30) can support skin barrier health. Topical therapies such as retinoids or benzoyl peroxide may also be needed in the maintenance of acne, to prevent follicular blockage and reduce new lesion formation. 

Avoiding triggers such as a high-glycaemic diet, or using irritating skincare products can help with the prevention of acne. 

Regular check-ins with a dermatologist will ensure early intervention if new lesions appear. 

Remain conssitent, as acne-prone skin can relapse months or even years after initial clearance without maintenance care. 
"""

rag_answer = """ 
After successful treatment for acne, there are several strategies that can help prevent a recurrence. These include:

1. Maintaining a consistent skincare routine: This includes cleansing, toning, and moisturizing regularly. It is also important to use products that are specifically designed to help prevent acne, such as acne-fighting creams or serums.

2. Avoiding triggers: Certain triggers, such as stress, hormonal changes, and certain foods, can cause acne to recur. Identifying and avoiding these triggers can help prevent future breakouts.

3. Regular checkups: Regular checkups with a dermatologist can help identify any new or worsening acne and ensure that treatment is ongoing as needed.

4. Lifestyle changes: Lifestyle changes, such as getting enough sleep, eating a healthy diet, and exercising regularly, can also help prevent acne recurrence.

5. Prescription medication: In some cases, prescription medication may be necessary to prevent acne from recurring. This can include antibiotics, anti-inflammatory medications, or hormonal treatments.

It is important to remember that everyone's experience with acne is different, and what works for one person may not work for another. It is always best to work closely with a dermatologist to develop a personalized treatment plan that
"""

# Run BERTScore (using 'microsoft/deberta-xlarge-mnli' for good performance)
P, R, F1 = score([rag_answer], [human_answer], lang="en", model_type="bert-base-uncased")

print(f"BERTScore Precision: {P.mean().item():.3f}")
print(f"BERTScore Recall: {R.mean().item():.3f}")
print(f"BERTScore F1: {F1.mean().item():.3f}")

