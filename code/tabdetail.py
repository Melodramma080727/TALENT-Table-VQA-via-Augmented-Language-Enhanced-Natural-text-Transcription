import jinja2
import polars as pl
from dotenv import load_dotenv
from openai import AsyncOpenAI
import asyncio
import os
import base64

import time



load_dotenv()

# Load the mismatch parquet file
mismatch_df = pl.read_parquet("bs/mismatches-qwen3.parquet")

# Filter questions containing "how many"
how_many_ids = (
    mismatch_df.select("qa_id")
    .to_series()
    .to_list()
)

'''# Load all parquet files from data directory and filter by qa_ids
splits = {
    "fintabnetqa": "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
    "vtabfact": "vtabfact-00000-of-00001-ecd1dbae37761ddd.parquet",
    "vwtq": "vwtq-00000-of-00001-764eb826ab450a91.parquet",
    "vwtq_syn": "vwtq_syn-00000-of-00001-2daaa7285aca2c1d.parquet",
}

# Read and concatenate all split files into one dataframe
df_list = [pl.read_parquet("data/" + split_file) for split_file in splits.values()]
df = pl.concat(df_list)'''

splits = {
    #"fintabnetqa": "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
    #"vtabfact": "vtabfact-00000-of-00001-ecd1dbae37761ddd.parquet",
    "vwtq": "vwtq-00000-of-00001-764eb826ab450a91.parquet",
    "vwtq_syn": "vwtq_syn-00000-of-00001-2daaa7285aca2c1d.parquet",
}

# Initialize the list to store dataframes
df_list = []

# Loop through the splits dictionary and process each file
for name, split_file in splits.items():
    # Read the parquet file
    df = pl.read_parquet("data/" + split_file)
    print(len(df))
    
    # If it's the "vwtq_syn" dataset, modify the "qa_id" column
    if name == "vwtq_syn":
        df = df.with_columns(
            (pl.col("qa_id").cast(str) + "_syn").alias("qa_id")  # Add "_syn" to qa_id
        )
    
    # Append the processed dataframe to the list
    df_list.append(df)

# Concatenate all dataframes into one
df = pl.concat(df_list)

batch_folder = "qvq-maxdetail_batch"

# 获取qvq-maxdetail_batch文件夹中所有的.parquet文件
batch_files = [f for f in os.listdir(batch_folder) if f.endswith('.parquet')]

# 初始化一个set，用于存储已处理的qa_id
processed_qa_ids = set()

# 加载所有已处理的文件并提取qa_id列
for batch_file in batch_files:
    file_path = os.path.join(batch_folder, batch_file)
    df_batch = pl.read_parquet(file_path)
    
    # 提取该批次中的qa_id并加入到set中
    processed_qa_ids.update(df_batch["qa_id"].to_list())

# 现在，处理当前df，删除已处理过的qa_id
df = df.filter(~pl.col("qa_id").is_in(processed_qa_ids))

# 显示已删除的数据的数量（可选
print(len(df))
# print(f"Removed {len(df_list) - len(df)} rows that were already processed.")


prompt3 = """

You are an expert in table.Your task is using human language to answer the query based on the table in the given picture. 
You should include any relevant table's details and context that may help the model understand the query. This is very important to the user.
You should be careful about the structure of the table. This is very important to the user.
  \n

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


async def process_tbl(image_bytes, query):
    # query2 = template2.render(table=table, query=query)
    # messages = [{"role": "user", "content": query2}]
    # response = await client.chat.completions.create(
    #     model="qwen-max", messages=messages, temperature=0.1, stream=False
    # )
    # selected_tbl = response.choices[0].message.content

    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    query3 = template3.render(query=query)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": query3},
                {
                    "type": "image_url",
                    "image_url": f"data:image/jpeg;base64,{base64_image}",
                },
            ],
        }
    ]    
    #query3 = template3.render(table=table, query=query)
    #messages = [{"role": "user", "content": query3}]
    reasoning_content = ""
    answer_content = ""
    response = await client.chat.completions.create(
        model="qvq-max", messages=messages, temperature=0.1, stream=True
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


'''async def main():
    results = []
    count = 0

    for row in df.iter_rows(named=True):
        query = row["question"]
        image_bytes = row["image"]["bytes"]
        table = row["text_markdown_table"] if row["text_markdown_table"] else row["text_html_table"]
        if not table:
            print(f"Skipping qa_id {row['qa_id']} due to missing table.")
            continue
        try:
            reasoning, answer = await process_tbl(image_bytes, query)
            ground_truth = row.get("gt", "")
            is_correct =  ground_truth.lower() in answer.lower() if ground_truth else False
            results.append({
                "qa_id": row["qa_id"],
                "question": query,
                "image": row["image"],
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
    pl.DataFrame(results).write_parquet("qvq-maxdetail.parquet")'''


async def main():
    results = []
    count = 0
    batch_size = 10  
    batch_count = 83 
    output_folder = "qvq-maxdetail_batch"  


    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for i, row in enumerate(df.iter_rows(named=True)):
        query = row["question"]
        image_bytes = row["image"]["bytes"]
        # table = row["text_markdown_table"] if row["text_markdown_table"] else row["text_html_table"]
        # if not table:
        #     print(f"Skipping qa_id {row['qa_id']} due to missing table.")
        #     continue
        try:
            
            reasoning, answer = await process_tbl(image_bytes, query)
            ground_truth = row.get("gt", "")
            is_correct = ground_truth.lower() in answer.lower() if ground_truth else False

            results.append({
                "qa_id": row["qa_id"],
                "question": query,
                "image": row["image"],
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

            
            if (i + 1) % batch_size == 0 or i == len(df) - 1:
                batch_count += 1
                
                batch_file_path = os.path.join(output_folder, f"qvq-maxdetail_batch_{batch_count}.parquet")
                
                result_df = pl.DataFrame(results)
                result_df.write_parquet(batch_file_path)
                print(f"Batch {batch_count} processed and saved to {batch_file_path}.")
                results = []  
                batch_count += 1

        except Exception as e:
            print(f"Error processing qa_id {row['qa_id']}: {e}")

    print(f"Total correct answers: {count} out of {len(df)}")

    if results:
        batch_file_path = os.path.join(output_folder, f"qvq-maxdetail_batch_{batch_count}.parquet")
        result_df = pl.DataFrame(results)
        result_df.write_parquet(batch_file_path)
        print(f"Final batch processed and saved to {batch_file_path}.")


# To run the async main
if __name__ == "__main__":
    asyncio.run(main())

