import base64
import os
import time

import polars as pl
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("DASHSCOPE_KEY"),
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

prompt = """
    You are an expert in HTML. Your task is to convert the table in the given picture into HTML table code.
    
    ## instructions
    1. You should be careful about the structure of the table. This is very important to the user.
    2. You should be careful, lines might be missing in the table.
    3. Data may be missing in some cells. DO NOT FABRICATE or CREATE fake data.
    4. DO NOT use rowspan and colspan for <td>. Use empty <td> pair instead.
    5. DO NOT set any style for <td> tags.
    6. You should be careful about the content of the table. This is very important to the user.
    7. You should be careful about the number of rows and columns in the table. This is very important to the user.
    8. You should be careful about the number of cells in the table. This is very important to the user.
    
    ## output
    1. You should only output the HTML code.
"""

splits = {
    "fintabnetqa": "fintabnetqa-00000-of-00001-c337fe9eb7a70460.parquet",
    "vtabfact": "vtabfact-00000-of-00001-ecd1dbae37761ddd.parquet",
    "vwtq": "vwtq-00000-of-00001-764eb826ab450a91.parquet",
    "vwtq_syn": "vwtq_syn-00000-of-00001-2daaa7285aca2c1d.parquet",
}
df = pl.read_parquet("data/" + splits["fintabnetqa"])

# Select the required columns
selected_df = df.select(["qa_id", "image", "text_html_table"])

# Get the first row
first_row = selected_df.row(0)

# Extract image data from the first row
image_data = first_row[1]  # Index 1 corresponds to 'image' column

# Try to open the image


async def get_html_table(image_bytes):
    base64_image = base64.b64encode(image_bytes).decode("utf-8")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": f"data:image/jpeg;base64,{base64_image}",
                },
            ],
        }
    ]
    response = await client.chat.completions.create(
        model="qwen-vl-max", messages=messages, temperature=0.1, stream=False
    )
    return response.choices[0].message.content


# Try to open the image and run the async function
async def process_all_rows():
    results = []
    # Process first 10 rows for testing (remove the [:10] for all rows)
    for row in selected_df.iter_rows():
        start = time.time()
        try:
            html_result = await get_html_table(row[1]["bytes"])
            results.append(
                {
                    "qa_id": row[0],
                    "generated_html": html_result,
                    "original_html": row[2],
                }
            )
            with open(f"results/{row[0]}.html", "w") as wf:
                wf.write(html_result)
            print(f"Processed qa_id: {row[0]}, time taken: {time.time() - start}")
        except Exception as e:
            print(f"Error processing qa_id {row[0]}: {e}")

    # Create a new DataFrame with results
    result_df = pl.DataFrame(results)

    # Save the results
    result_df.write_parquet("data/generated_tables.parquet")
    print(f"Processed {len(results)} rows and saved to generated_tables.parquet")


async def main():
    await process_all_rows()


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
