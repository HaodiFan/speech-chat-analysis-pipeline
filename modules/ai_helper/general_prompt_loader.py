import os.path

from modules.llm_utils.langchain_zhipu import ChatZhipuAI
from langchain_core.documents.base import Document
from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from langchain.prompts import PromptTemplate
from langchain.chains.llm import LLMChain
from pathlib import Path
import yaml
from loguru import logger
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_community.document_loaders.word_document import Docx2txtLoader
from langchain_community.document_loaders import TextLoader

MODULE_PROMPT_PATH = Path(__file__).parent / 'modules_prompt.yaml'
with open(MODULE_PROMPT_PATH, 'r', encoding='utf-8') as f:
    MODULE_CONFIGS = yaml.load(f, Loader=yaml.FullLoader)


class GeneralPromptLoader:
    def __init__(self, llm_api_key):
        self.chat_model = ChatZhipuAI(model_name='chatglm_turbo', zhipuai_api_key=llm_api_key)

    @staticmethod
    def load_input(input_raw):
        def load_file(input):
            if input_raw.suffix == '.pdf':
                loader = PDFPlumberLoader(str(input))
                _docs = loader.load()
            elif input_raw.suffix in ('.txt', '.md'):
                loader = TextLoader(str(input))
                _docs = loader.load()
            elif input_raw.suffix == '.docx':
                loader = Docx2txtLoader(str(input))
                _docs = loader.load()
            return _docs

        if isinstance(input_raw, Path):
            docs = load_file(input_raw)
            output = {'context': docs}
        elif isinstance(input_raw, str):
            docs = [Document(page_content=input_raw)]
            output = {'context': docs}
        elif isinstance(input_raw, dict):
            output = {}
            for key in input_raw:
                value = input_raw[key]
                if key == 'context':
                    if isinstance(value, Path):
                        docs = load_file(value)
                        output = {'context': docs}
                    elif isinstance(value, str):
                        docs = [Document(page_content=value)]
                        output = {'context': docs}
                    else:
                        raise ValueError(f"Unsupported document type: {value}")
                else:
                    output[key] = value
        else:
            raise ValueError("Unsupported document type")
        return output

    def stuff_load_prompt(self, prompt_template, input_raw):
        docs_dict = self.load_input(input_raw)
        document_prompt = PromptTemplate(
            input_variables=["page_content"],
            template="{page_content}"
        )
        # prompt_template = """帮我写一个以下文章的总结:
        # "{context}"
        # CONCISE SUMMARY:"""
        prompt = PromptTemplate.from_template(prompt_template)
        docs = docs_dict['context']
        del docs_dict['context']
        if docs_dict:
            prompt = prompt.partial(**docs_dict)
        document_variable_name = "context"
        # Define LLM chain
        llm_chain = LLMChain(llm=self.chat_model, prompt=prompt)

        # Define StuffDocumentsChain
        stuff_chain = StuffDocumentsChain(llm_chain=llm_chain,
                                          document_variable_name=document_variable_name,
                                          document_prompt=document_prompt)
        stuff_res = stuff_chain.invoke({'input_documents': docs})
        return stuff_res

    def load_module_prompt(self, module_key, input_raw=None, test=False):
        if test:
            input_raw = MODULE_CONFIGS.get('modules', {}).get(module_key[0], {}).get(module_key[1], {}).get(
                'test_input')
        assert input_raw, "You need to input your input raw in either yaml config or your input."
        logger.info(f"INPUT: {input_raw}")
        try:
            if os.path.isfile(input_raw):
                input_raw = Path(input_raw)
        except:
            pass

        module_configs = MODULE_CONFIGS.get('modules', {}).get(module_key[0], {}).get(module_key[1], {})
        if not module_configs:
            raise Exception(f"{module_key} is not implemented.")
        res = self.stuff_load_prompt(prompt_template=module_configs['prompt'],
                                     input_raw=input_raw)
        return res.get('output_text')


if __name__ == "__main__":
    ins = GeneralPromptLoader(llm_api_key='<REDACTED_TOKEN>')
    res = ins.load_module_prompt(module_key=['常见问答', '数据分析'],
                                 # input_raw=input_paragraph,
                                 test=True)
    print(res)
