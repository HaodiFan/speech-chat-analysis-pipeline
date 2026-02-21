import json
import re
import time

from langchain.chains.combine_documents.stuff import StuffDocumentsChain
from langchain.chains.llm import LLMChain
from langchain.prompts import PromptTemplate
from langchain_core.documents.base import Document

from langchain.output_parsers import PydanticOutputParser, OutputFixingParser

from loguru import logger
from tenacity import retry, stop_after_attempt, wait_random

from modules.llm_utils.langchain_zhipu import ChatZhipuAI
from modules.summarizer.output_parser import TranscriptAngles, QAPair, QAPairs, TranscriptAngle, FixedTranscript


class TranscriptSummarizerException(Exception):
    class StepException(Exception):
        pass


class TranscriptSummarizer:
    def __init__(self, llm_api_key, lang='zh'):
        self.chat_model = ChatZhipuAI(model_name='chatglm_turbo', zhipuai_api_key=llm_api_key)
        self.chat_model_better = ChatZhipuAI(model_name='chatglm_turbo', zhipuai_api_key=llm_api_key)
        self.transcript = None
        self.general_summarization = None
        self.angles = None
        self.lang = lang

    def generate_language_specific_prompt(self):
        if self.lang == 'zh':
            return '\n注意：返回结果为中文.'
        elif self.lang == 'en':
            return '\nImportant: Your output should be in English.'

    @staticmethod
    def generate_timestamp_prompt():
        return f"\nTS: {str(int(time.time() * 1000))}"

    @staticmethod
    def english_stringfy_string(input):
        return re.sub('，', ', ', input)

    @retry(wait=wait_random(min=1, max=3), stop=stop_after_attempt(3))
    def fix_asr_input(self, transcript_raw):
        parser = PydanticOutputParser(pydantic_object=FixedTranscript)
        prompt = """你是一个经验丰富，擅长中文和英文的双语阅读者，我会给你一段通过语音转文字(ASR)AI算法识别出来的.wav文件的transcript。
这段transcript绝大部分是正确的，还有一部分会出现发音类似但识别错误的情况，因此导致该段识别结果无法被理解。
你需要帮我把错误的识别结果通过上下文理解成正确的，保留原本识别正确的部分。
请按照以下流程
1）找到有语法错误或者和上下文明显不相关的部分（几个词语）
2）通过上下文，判断错误的部分应该是什么字。通常二者发音很相近或错误的表述遗漏了几个字符（音频声音太轻的原因）。
Step by step
最终返回我修正过后的Transcript，请返回我JSON格式.{format_instructions}
                "{transcript}"
                MODIFIED TRANSCRIPT:""" + f"TS:{str(int(time.time() * 1000))}"
        prompt = prompt.format(transcript=transcript_raw,
                               format_instructions=parser.get_format_instructions())
        logger.info(prompt)
        res_content = self.chat_model.predict(prompt)
        res_content = self.english_stringfy_string(res_content)
        fixed_transcript = parser.parse(res_content)
        fixed_transcript = fixed_transcript.dict()['FixedTranscript']
        return fixed_transcript

    def generate_general_summarize_transcript(self, transcript: str):
        self.transcript = transcript
        doc = Document(page_content=transcript)
        document_prompt = PromptTemplate(
            input_variables=["page_content"],
            template="{page_content}"
        )
        prompt_template = """帮我总结下面这段Transcript,注意：总结中需要包含所有论点论据:
        "{context}"
        CONCISE SUMMARY:""" + self.generate_language_specific_prompt()
        prompt = PromptTemplate.from_template(prompt_template)

        document_variable_name = "context"
        # Define LLM chain
        llm_chain = LLMChain(llm=self.chat_model, prompt=prompt)

        # Define StuffDocumentsChain
        stuff_chain = StuffDocumentsChain(llm_chain=llm_chain,
                                          document_variable_name=document_variable_name,
                                          document_prompt=document_prompt)
        stuff_res = stuff_chain.invoke({'input_documents': [doc]})
        self.general_summarization = stuff_res.get('output_text')
        return stuff_res.get('output_text')

    @retry(wait=wait_random(min=1, max=3), stop=stop_after_attempt(3))
    def fix_json(self, input_str):
        logger.info("Starts to reformat JSON str.")
        # logger.info(input_str)
        try:
            json.loads(input_str)
            logger.success("Input_str is in JSON format.")
            return input_str
        except json.decoder.JSONDecodeError as e:
            prompt = """我会给你一个json格式的string，我尝试用json.loads读取失败，请帮我把当前输出变成json可读格式，请直接返回修改后的JSON。输入如下：
Input:
{input_str}
json.loads(input_str)报错信息如下：
ERROR:
{json_error}

Output:
{{Your answer}}
""" + self.generate_language_specific_prompt() + self.generate_timestamp_prompt()
            prompt = prompt.format(input_str=input_str,
                                   json_error=str(e), ) + f'timestamp={str(int(time.time() * 1000))}'
            res_content = self.chat_model.predict(prompt)
            res_content = self.english_stringfy_string(res_content)
            logger.warning("Current res_content")
            logger.info(res_content)
            json.loads(res_content)
            logger.success(f"Reformatted JSON str: \n {res_content}")
            return res_content

    @retry(wait=wait_random(min=1, max=3), stop=stop_after_attempt(5))
    def generate_transcript_analysis_angles(self):
        parser = PydanticOutputParser(pydantic_object=TranscriptAngles)
        retry_parser = OutputFixingParser.from_llm(parser=parser, llm=self.chat_model)
        parser2 = PydanticOutputParser(pydantic_object=TranscriptAngle)
        retry_parser2 = OutputFixingParser.from_llm(parser=parser2, llm=self.chat_model)

        if not self.general_summarization:
            raise TranscriptSummarizerException.StepException('You need to do transcript summarization first.')
        prompt = """我会给你提供一段Transcript的总结，
你需要根据该总结，分析出这段Transcript中所包含的领域，
同时你还需要总结出，假如你是该领域的专家，你会关注该Transcript的角度/问题。
领域+领域角度/问题是一个组合，如果该Transcript包含多个主题，返回多个领域+领域角度/问题组合。返回JSON。 
{format_instructions}
Input:
{transcript_summary}
Output:
<Your answer>""" + self.generate_language_specific_prompt() + self.generate_timestamp_prompt()

        logger.debug("try to generate nodes")
        prompt = prompt.format(transcript_summary=self.general_summarization,
                               format_instructions=parser.get_format_instructions())
        res_content = self.chat_model.predict(prompt)
        res_content = self.english_stringfy_string(res_content)
        logger.debug(prompt)
        logger.info(res_content)
        try:
            # labels = parser.parse(res_content)
            logger.info("Will use parser1 with retry parser")
            labels = retry_parser.parse(res_content)
            labels = labels.dict()['transcriptAngles']
            logger.success('parser 1 success.')
        except Exception as e:
            logger.error(str(e))
            logger.debug("Will use parser2 to parse.")
            labels = []
            res_content = self.fix_json(res_content)
            for raw_res in json.loads(res_content):
                label = retry_parser2.parse(json.dumps(raw_res))
                labels.append(label)
            logger.success('parser 2 success.')

        logger.debug(labels)
        self.angles = [i.__dict__ if not isinstance(i, dict) else i for i in labels]
        return [i.__dict__ if not isinstance(i, dict) else i for i in labels]

    @retry(wait=wait_random(min=1, max=3), stop=stop_after_attempt(5))
    def generate_QAPairs_by_analysis_angle(self, additional_analysis_angles=None):
        parser = PydanticOutputParser(pydantic_object=QAPairs)
        parser2 = PydanticOutputParser(pydantic_object=QAPair)
        retry_parser = OutputFixingParser.from_llm(parser=parser, llm=self.chat_model)
        retry_parser2 = OutputFixingParser.from_llm(parser=parser2, llm=self.chat_model)

        prompt = """我会给你提供一段Transcript，
{transcript_angle_description},
你需要依据Transcript原文，按照上述角度，回答客户的如下几个问题：
{questions}，
返回JSON。 
{format_instructions}
注意：回答一定要依据Transcript。
Input:
{transcript}
Output:
<Your answer>""" + self.generate_language_specific_prompt() + self.generate_timestamp_prompt()

        outputs = []
        for angle in self.angles:
            transcript_angle_description = f'本段Transcript包含了关于{angle["field"]}领域的信息。全文主要角度为{",".join(angle["angles"])}。'
            questions = '\n'.join(angle['questions'])
            cur_prompt = prompt.format(transcript_angle_description=transcript_angle_description,
                                       questions=questions,
                                       format_instructions=parser.get_format_instructions(),
                                       transcript=self.transcript)
            logger.debug(cur_prompt)
            res_content = self.chat_model.predict(cur_prompt)
            res_content = self.english_stringfy_string(res_content)
            logger.info(res_content)
            try:
                logger.info("Starts to use parser 1. ")
                qapairs = retry_parser.parse(res_content)
                qapairs = qapairs.dict()['QApairs']
                logger.success('parser 1 success.')

            except:
                logger.info("Will use parser2 to parse.")
                qapairs = []
                res_content = self.fix_json(res_content)
                for raw_res in json.loads(res_content):
                    label = retry_parser2.parse(json.dumps(raw_res))
                    qapairs.append(label)
                logger.success('parser 2 success.')

            logger.info(qapairs)
            outputs.extend(qapairs)

            if additional_analysis_angles:
                questions = '\n'.join(additional_analysis_angles)
                prompt2 = """我会给你提供一段Transcript，
你需要依据Transcript原文，回答客户的如下几个问题：
{questions}，
返回JSON。 
{format_instructions}
Input:
{transcript}
Output:
<Your answer>""" + self.generate_language_specific_prompt() + self.generate_timestamp_prompt()
                cur_prompt = prompt2.format(questions=questions,
                                            format_instructions=parser.get_format_instructions(),
                                            transcript=self.transcript)
                logger.debug(cur_prompt)
                res_content = self.chat_model.predict(cur_prompt)
                res_content = self.english_stringfy_string(res_content)
                try:
                    logger.info("Will use parser 1 ")
                    qapairs = retry_parser.parse(res_content)
                    logger.success('parser 1 success.')

                except:
                    logger.info("Will use parser2 to parse.")
                    qapairs = []
                    res_content = self.fix_json(res_content)
                    for raw_res in json.loads(res_content):
                        label = retry_parser2.parse(json.dumps(raw_res))
                        qapairs.append(label)
                    logger.success('parser 2 success.')

                outputs.extend(qapairs)
        outputs = [i.__dict__ if not isinstance(i, dict) else i for i in outputs]
        return outputs

    @retry(wait=wait_random(min=1, max=3), stop=stop_after_attempt(5))
    def answer_with_source(self, question):
        pass

    def general_answer_question(self, question, transcript=None):
        if transcript:
            doc = Document(page_content=transcript)
        else:
            doc = Document(page_content=self.transcript)

        document_prompt = PromptTemplate(
            input_variables=["page_content"],
            template="{page_content}"
        )
        prompt_template = """根据我给到的Transcript, 回答我提出的问题: """ + question + """
                "{context}"
                CONCISE SUMMARY:""" + f"TS:{str(int(time.time() * 1000))}"
        prompt = PromptTemplate.from_template(prompt_template)

        document_variable_name = "context"
        # Define LLM chain
        llm_chain = LLMChain(llm=self.chat_model, prompt=prompt)

        # Define StuffDocumentsChain
        stuff_chain = StuffDocumentsChain(llm_chain=llm_chain,
                                          document_variable_name=document_variable_name,
                                          document_prompt=document_prompt)
        stuff_res = stuff_chain.invoke({'input_documents': [doc]})
        self.general_summarization = stuff_res.get('output_text')
        return stuff_res.get('output_text')

    def clear_cache(self):
        self.transcript = None
        self.general_summarization = None
        self.angles = None

    def main(self, transcript, additional_angles=None):
        general_summarization = self.generate_general_summarize_transcript(transcript)
        auto_generated_angles = self.generate_transcript_analysis_angles()
        QA_pairs = self.generate_QAPairs_by_analysis_angle(additional_analysis_angles=additional_angles)
        self.clear_cache()
        return {'summarization': general_summarization,
                'transcript_brief': auto_generated_angles,
                'QA_pairs': QA_pairs}
