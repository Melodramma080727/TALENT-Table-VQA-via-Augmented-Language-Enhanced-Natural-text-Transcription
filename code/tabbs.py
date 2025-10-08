import base64
import os
import time

import jinja2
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

# Read and concatenate all split files into one dataframe
df_list = [pl.read_parquet("data/" + split_file) for split_file in splits.values()]
df = pl.concat(df_list)

# Select the required columns
selected_df = df.select(["qa_id", "image", "question", "gt"])


prompt1 = """
You are an expert in markdown. Your task is to convert the table in the given picture into markdown table code.
    
    ## instructions
    1. You should be careful about the structure of the table. This is very important to the user.
    2. You should be careful, lines might be missing in the table.
    3. Data may be missing in some cells. DO NOT FABRICATE or CREATE fake data.
    4. You should be careful about the content of the table. This is very important to the user.
    5. Cells may be merged which caused empty cells. Fill out those empty cells according to the merged data
    
    ## output
    1. You should only output the markdown code.
"""


prompt2 = """
    Instruction: Select columns / rows from the given table that are relevant to the query. \n
    <example>
    Table: | Round | Pick | Name | Position | College |
| 1 | 9 | Brian Urlacher | S | New Mexico |
| 2 | 39 | Mike Brown | S | Nebraska |
| 3 | 69 | Dez White | WR | Georgia Tech |
| 3 | 87 | Dustin Lyman | TE | Wake Forest |
| 4 | 125 | Reggie Austin | DB | Wake Forest |
| 6 | 170 | Frank Murphy | WR | Kansas State |
| 6 | 174 | Paul Edinger | K | Michigan State |
| 7 | 223 | James Cotton | DE | Ohio State |
| 7 | 254 | Michael Green | S | Northwestern State |
    Query: 	how many players attended wake forest university before being drafted?
    Selected columns / rows: | 3 | 87 | Dustin Lyman | TE | Wake Forest |
| 4 | 125 | Reggie Austin | DB | Wake Forest |
    
    Table: |                                      | Year Ended December 31, |         |         |
|--------------------------------------|------------------------|---------|---------|
|                                      | 2004                   | 2003    | 2002    |
| **Stock Option Plans:**              |                        |         |         |
| Average risk free interest rate      | 3.14%                  | 2.52%   | 3.9%    |
| Average expected life (years)        | 4                      | 4       | 4       |
| Volatility                           | 67%                    | 78%     | 80%     |
| **Stock Purchase Plans:**            |                        |         |         |
| Average risk free interest rate      | 1.39%                  | 1.36%   | 1.71%   |
| Average expected life (years)        | 1.29                   | 0.5     | 0.5     |
| Volatility                           | 60%                    | 48%     | 48%     |
    Query: What was the average risk free interest rate for the Stock Option Plans in 2004?
    Selected columns / rows: | Average risk free interest rate      | 3.14%                  | 
    
    Table: | Segment                      | End Market                  | Key Competitors                                                                 |
|------------------------------|-----------------------------|--------------------------------------------------------------------------------|
| Energy                       | Drilling & Production / Automation | DeBeers Group (Element Six), Schlumberger Ltd., Weatherford International Ltd., General Electric (Luftkin), Baker Hughes, BORETS, and Novomet |
| Energy                       | Bearings & Compression      | Compression Products International, Hoerbiger Holdings AG, John Crane, Kingsbury |
| Engineered Systems           | Printing & Identification   | Danaher Corp. (Videojet), Domino Printing                                      |
| Engineered Systems           | Industrials                 | Oshkosh Corp. (McNeilus), Siemens AG (Weiss GmbH), Challenger Lifts, Labrie Enviroquip Group, and numerous others |
| Fluids                       | Fluid Transfer              | Danaher Corp. (Gilbarco Veeder-Root), Franklin Electric, Gardner Denver, Inc. (Emco Wheaton) |
| Fluids                       | Pumps                       | IDEX Corp, Ingersoll Rand, ITT, SPX Corp.                                      |
| Refrigeration & Food Equipment | Refrigeration              | Hussman Corp., Lennox International (Kysor/Warren), Alfa Laval                 |
| Refrigeration & Food Equipment | Food Equipment             | Manitovoo Company, Illinois Tool, Middleby                                     |
    Query: What is the end market for the Engineered Systems segment?
    Selected columns / rows: 
    </example>
    
    Table: {{ table }}
    Query: {{ query }}
    Selected columns / rows: <answer>
"""
template2 = jinja2.Template(prompt2)


prompt3 = """
Instruction: Answer the query based on the given table. \n
<example>
Table: | Round | Pick | Name | Position | College |
| 1 | 9 | Brian Urlacher | S | New Mexico |
</example>

Table: {{ table }}
Query: {{ query }}
Answer: <answer>
"""


async def process_tbl(image_data, query):
    # Convert the image data to a base64 string
    base64_image = base64.b64encode(image_data).decode("utf-8")
    # Create the prompt with the image data
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt1},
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
    table_markdown = response.choices[0].message.content
    query2 = template2.render(table=table_markdown, query=query)
    messages = [{"role": "user", "content": query2}]
    response = await client.chat.completions.create(
        model="qwen-max", messages=messages, temperature=0.1, stream=False
    )
    selected_tbl = response.choices[0].message.content
    query3 = template3.render(table=selected_tbl, query=query)
    messages = [{"role": "user", "content": query3}]
    response = await client.chat.completions.create(
        model="qwen-max", messages=messages, temperature=0.1, stream=False
    )
    answer = response.choices[0].message.content
    return table_markdown, selected_tbl, answer


template3 = jinja2.Template(prompt3)  # Add this line to define template3


async def process_dataset(limit=10):
    """Process the dataset and store results"""
    results = []
    batch_size = 10
    batch_count = 0

    # Process rows up to the limit
    for i, row in enumerate(selected_df.iter_rows()):
        if i >= limit:
            break

        qa_id = row[0]
        image_data = row[1]
        question = row[2]
        ground_truth = row[3]

        try:
            # Process the table
            table_markdown, selected_tbl, answer = await process_tbl(
                image_data["bytes"], question
            )

            # Store results
            results.append(
                {
                    "qa_id": qa_id,
                    "question": question,
                    "table_markdown": table_markdown,
                    "selected_table": selected_tbl,
                    "answer": answer,
                    "ground_truth": ground_truth,
                }
            )

            print(f"Processed {i+1}/{limit}: qa_id {qa_id}")

            # Write batch to parquet file every 10 rows
            if len(results) >= batch_size:
                batch_count += 1
                # Create a new DataFrame with results
                result_df = pl.DataFrame(results)

                # Create results directory if it doesn't exist
                os.makedirs("results", exist_ok=True)

                # Save or append to the results file
                output_file = "results/processed_tables.parquet"
                if os.path.exists(output_file):
                    # Read existing data
                    existing_df = pl.read_parquet(output_file)
                    # Concatenate with new results
                    result_df = pl.concat([existing_df, result_df])

                # Save the combined results
                result_df.write_parquet(output_file)
                print(f"Saved batch {batch_count} with {len(results)} rows")

                # Clear the list for the next batch
                results = []

        except Exception as e:
            print(f"Error processing qa_id {qa_id}: {e}")

    # Save any remaining results
    if results:
        batch_count += 1
        result_df = pl.DataFrame(results)
        result_df.write_parquet(f"results/processed_tables_batch_{batch_count}.parquet")
        print(f"Saved final batch {batch_count} with {len(results)} rows")

    print(f"Processing complete. Total batches: {batch_count}")


async def main():
    await process_dataset(limit=2000)  # Process 10 rows for testing


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
