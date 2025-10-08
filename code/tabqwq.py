import jinja2
import polars as pl
from dotenv import load_dotenv
from openai import AsyncOpenAI
import asyncio
import os

load_dotenv()

# Load the mismatch parquet file
mismatch_df = pl.read_parquet("bs/mismatches-qwen3.parquet")

# Filter questions containing "how many"
how_many_ids = (
    mismatch_df.select("qa_id")
    .to_series()
    .to_list()
)

# Load all parquet files from data directory and filter by qa_ids
splits = {
    "fintabnetqa": "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
    "vtabfact": "vtabfact-00000-of-00001-ecd1dbae37761ddd.parquet",
    "vwtq": "vwtq-00000-of-00001-764eb826ab450a91.parquet",
    "vwtq_syn": "vwtq_syn-00000-of-00001-2daaa7285aca2c1d.parquet",
}

# Read and concatenate all split files into one dataframe
df_list = [pl.read_parquet("data/" + split_file) for split_file in splits.values()]
df = pl.concat(df_list)

# Efficiently filter rows in df where qa_id is in how_many_ids
filtered_df = df.filter(pl.col("qa_id").is_in(how_many_ids))

# Display results
print(f"Found {len(how_many_ids)} questions containing 'how many'")
print(f"Total matching rows across all data files: {len(filtered_df)}")

# Define ACTUAL running table!!!
# !!!
df = filtered_df


prompt3 = """
Instruction: Use human language to answer the query based on the given table. 
You should include any relevant details and context that may help the model understand the query. 
This is very important to the user.  \n

Table: {{ table }}
Query: {{ query }}
Answer: <answer>
"""

template3 = jinja2.Template(prompt3)


# prompt4 = """
# Instruction: As d the given table. \n
# Table: {{ table }}
# Query: {{ query }}
# Answer: <answer>
# """
# template4 = jinja2.Template(prompt4)


client = AsyncOpenAI(
    api_key=os.getenv("DASHSCOPE_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)


async def process_tbl(table, query):
    # query2 = template2.render(table=table, query=query)
    # messages = [{"role": "user", "content": query2}]
    # response = await client.chat.completions.create(
    #     model="qwen-max", messages=messages, temperature=0.1, stream=False
    # )
    # selected_tbl = response.choices[0].message.content
    query3 = template3.render(table=table, query=query)
    messages = [{"role": "user", "content": query3}]
    reasoning_content = ""
    answer_content = ""
    response = await client.chat.completions.create(
        model="qwen3-235b-a22b", messages=messages, temperature=0.1, stream=True
    )
    async for chunk in response:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        # 只收集思考内容
        if hasattr(delta, "reasoning_content") and delta.reasoning_content is not None:
            reasoning_content += delta.reasoning_content

        # 收到content，开始进行回复
        if hasattr(delta, "content") and delta.content:
            answer_content += delta.content
    return reasoning_content, answer_content


async def main():
    results = []
    count = 0
    for row in df.iter_rows(named=True):
        query = row["question"]
        table = row["text_markdown_table"] if row["text_markdown_table"] else row["text_html_table"]
        if not table:
            print(f"Skipping qa_id {row['qa_id']} due to missing table.")
            continue
        try:
            reasoning, answer = await process_tbl(table, query)
            ground_truth = row.get("gt", "")
            is_correct =  ground_truth.lower() in answer.lower() if ground_truth else False
            results.append({
                "qa_id": row["qa_id"],
                "question": query,
                "tbl": table,
                "reasoning": reasoning,
                "answer": answer,
                "ground_truth": ground_truth,
                "is_correct": is_correct,
            })
            print(f"Processed qa_id {row['qa_id']}")
            if not is_correct:
                print(f"Answer: {answer}, Ground Truth: {ground_truth}")
            else:
                count += 1
        except Exception as e:
            print(f"Error processing qa_id {row['qa_id']}: {e}")
    print(f"Total correct answers: {count} out of {len(df)}")
    pl.DataFrame(results).write_parquet("qwen3-mismatch.parquet")

# To run the async main
if __name__ == "__main__":
    asyncio.run(main())

