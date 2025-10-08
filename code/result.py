import asyncio
import json
import os
from pathlib import Path

import jinja2
import polars as pl
from dotenv import load_dotenv
from openai import AsyncOpenAI
import string
import re

load_dotenv()

client = AsyncOpenAI(
    api_key="emma-afa1be76ea27863b3dd72c4eb0f047b8",
    base_url="http://192.168.6.36:53698/v1",
)


def analyze_results():
    """Load and analyze results from the parquet file"""
    try:
        # Load the results file
        results_df = pl.read_parquet("qwen3-235b-a22b.parquet")

        # Extract answer and ground_truth columns
        mismatches = []

        # Iterate through rows to compare answers
        for row in results_df.select(
            ["qa_id", "question", "answer", "ground_truth"]
        ).iter_rows():
            qa_id, question, answer, ground_truth = row

            # Clean and normalize the strings for comparison
            answer_clean = str(answer).strip().lower()
            ground_truth_clean = str(ground_truth).strip().lower()

            # Check if there's a mismatch
            if (
                ground_truth_clean not in answer_clean
                and answer_clean not in ground_truth_clean
            ):
                mismatches.append(
                    {
                        "qa_id": qa_id,
                        "question": question,
                        "answer": answer,
                        "ground_truth": ground_truth,
                    }
                )

        # Create a DataFrame with mismatches
        if mismatches:
            mismatch_df = pl.DataFrame(mismatches)
            print(
                f"Found {len(mismatches)} mismatches out of {len(results_df)} total records"
            )

            # Save mismatches to a file
            mismatch_df.write_parquet("bs/mismatches-qwen3.parquet")
            print("Mismatches saved to bs/mismatches-qwen3.parquet")

            # Print first few mismatches as examples
            print("\nExample mismatches:")
            for i, mismatch in enumerate(mismatches[:5]):
                print(f"\n--- Mismatch {i+1} ---")
                print(f"Question: {mismatch['question']}")
                print(f"Answer: {mismatch['answer']}")
                print(f"Ground Truth: {mismatch['ground_truth']}")
        else:
            print("No mismatches found!")

    except Exception as e:
        print(f"Error analyzing results: {e}")


prompt = """
You are an expert in evaluating answers to questions about tables. You are given two answers <ans1> and <ans2>. YOUR task is to determine if the two answers are the same or not according to the question. If the two answers are the same, return "yes" else return "no".
## Instructions
1. Consider that numbers might be formatted differently 
(e.g., "$1,172.7" vs "1,172.7" vs "1172.7") or units might be specified differently 
(e.g., "million" vs "m" vs "1,000,000").
2. Be aware about the units of the numbers. For example, "0.123" and "0.123 billion gallons" are not equivalent.
3. Only output "yes" or "no". Do not output any other text.


Here are some examples:
<examples>
question: What is the end markets for the Engineered Systems segment?
<ans1> The end markets for the Engineered Systems segment are Printing & Identification and Industrials.</ans1>
<ans2> Printing & Identification, Industrials. </ans2>
Return: yes

question: What is the total amount due for the 2.875% Senior Notes due 2022?
<ans1> The total amount due for the 2.875% Senior Notes due 2022 is 400.0 </ans1>
<ans2> $400.0 </ans2>
Return: yes

question: What is the value of the Warranty reserve on December 31, 2010?
<ans1> The value of the Warranty reserve on December 31, 2010, was 11,832.</ans1>
<ans2> $11,832,000 </ans2>
Return: no

question: What is the Comprehensive Income (Loss) for the year ended December 31, 2017?
<ans1> The Comprehensive Income (Loss) for the year ended December 31, 2017, was $1,172.7</ans1>
<ans2> $1,172.7 million </ans2>
Return: no

question: What was the EPA Renewable Fuel Standard for Cellulosic Ethanol in 2015?
<ans1> 0.123 </ans1>
<ans2> 0.123 billion gallons </ans2>
Return: no

question: the score in 2005 be 7 - 6 (3) , 4 - 6 , 6 - 2
<ans1> 7 - 6 (3), 4 - 6, 6 - 2 </ans1>
<ans2> 1 </ans2>
Return: yes

question: malcolm brown have 3 more total apps than david burke
<ans1> Based on the provided data, Malcolm Brown has 56 total appearances, and David Burke has 53 total appearances. Therefore, it is correct that Malcolm Brown has 3 more total appearances (apps) than David Burke. </ans1>
<ans2> 1 </ans2>
Return: yes

question: andy tate be the shortest player on the bradford bull
<ans1>No, Andy Tate is not the shortest player on the Bradford Bulls. According to the provided data, Jason Crookes is the shortest player at 5 ft. Andy Tate's height is 6 ft 3 in.</ans1>
<ans2> 0 </ans2>
Return: yes

</examples>

question: {{ question }}
<ans1> {{ statement1 }} </ans1>
<ans2> {{ statement2 }} </ans2>
Return:
"""

prompt_template = jinja2.Template(prompt)


async def process_mismatch(row):
    """Process a single mismatch row"""
    qa_id = row["qa_id"]
    question = row["question"]
    answer = row["answer"]
    ground_truth = row["ground_truth"]

    # Render the template
    prompt = prompt_template.render(
        question=question, statement1=answer, statement2=ground_truth
    )

    # Call the API
    try:
        response = await client.chat.completions.create(
            model="qwen2.5-instruct-awq",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            stream=False,
        )

        result = response.choices[0].message.content

        # Extract <think>...</think> if present

        think_match = re.search(r"<think>(.*?)</think>", result, re.DOTALL)
        think = think_match.group(1).strip() if think_match else ""

        # Remove <think>...</think> from result to get ans
        ans = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()

        return {
            "qa_id": qa_id,
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "evaluation": ans,
            "reasoning": think,
        }
    except Exception as e:
        print(f"Error processing qa_id {qa_id}: {e}")
        return {
            "qa_id": qa_id,
            "question": question,
            "answer": answer,
            "ground_truth": ground_truth,
            "evaluation": f"Error: {str(e)}",
            "reasoning": "",
        }


async def process_batch(batch):
    """Process a batch of mismatches concurrently"""
    tasks = [process_mismatch(row) for row in batch]
    return await asyncio.gather(*tasks)


async def main():
    analyze_results()
    # Read the mismatches file
    mismatches_path = Path("bs/mismatches-qwen3.parquet")

    if not mismatches_path.exists():
        print(f"File not found: {mismatches_path}")
        return

    mismatches_df = pl.read_parquet(mismatches_path)
    # Process in batches
    batch_size = 10
    results = []
    for i in range(0, len(mismatches_df), batch_size):
        batch = mismatches_df[i : i + batch_size]
        batch_results = await process_batch(batch.to_dicts())
        results.extend(batch_results)
        # Save intermediate results
        result_df = pl.DataFrame(results)
        result_df.write_parquet("bs/evaluation_results-qwen3.parquet")
        print(f"Processed {i+batch_size} out of {len(mismatches_df)}")

    # Final save
    result_df = pl.DataFrame(results)
    result_df.write_parquet("bs/evaluation_results-qwen3.parquet")

    # Print summary
    yes_count = sum(1 for r in results if "yes" in r["evaluation"].strip().lower())
    no_count = sum(1 for r in results if "no" in r["evaluation"].strip().lower())
    error_count = len(results) - yes_count - no_count

    print(f"\nEvaluation Summary:")
    print(f"Total mismatches: {len(results)}")
    print(f"Equivalent answers (Yes): {yes_count} ({yes_count/len(results)*100:.2f}%)")
    print(f"Non-equivalent answers (No): {no_count} ({no_count/len(results)*100:.2f}%)")
    print(f"Errors: {error_count} ({error_count/len(results)*100:.2f}%)")

    print("\nResults saved to bs/evaluation_results.parquet")


if __name__ == "__main__":
    asyncio.run(main())

# if __name__ == "__main__":
#     analyze_results()
