import re
import time
from loguru import logger
from modules.llm_utils.langchain_zhipu import ChatZhipuAI
from tenacity import retry, stop_after_attempt, wait_random
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser
from modules.summarizer.output_parser import FixedTranscript
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks


class TranscriptPostProcessor:
    def __init__(self, llm_api_key, lang='zh'):
        self.chat_model = ChatZhipuAI(model_name='chatglm_turbo', zhipuai_api_key=llm_api_key)
        self.lang = lang
        self.paragraph_seg = pipeline(
            task=Tasks.document_segmentation,
            model='damo/nlp_bert_document-segmentation_chinese-base')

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
    def PP_fix_asr_input(self, transcript_raw):
        parser = PydanticOutputParser(pydantic_object=FixedTranscript)
        retry_parser = OutputFixingParser.from_llm(parser=parser, llm=self.chat_model)

        prompt = """你是一个经验丰富，擅长中文和英文的双语阅读者，我会给你一段通过语音转文字(ASR)AI算法识别出来的.wav文件的transcript。
这段transcript绝大部分是正确的，还有一部分会出现发音类似但识别错误的情况，因此导致该段识别结果无法被理解。
你需要帮我把错误的识别结果通过上下文理解成正确的，保留原本识别正确的部分。
请按照以下流程
1）找到有语法错误或者和上下文明显不相关的部分（几个词语）
2）通过上下文，判断错误的部分应该是什么字。通常二者发音很相近或错误的表述遗漏了几个字符（音频声音太轻的原因）。
Step by step
最终返回我修正过后的Transcript，请返回我JSON格式.{format_instructions}
                "{transcript}"
                MODIFIED TRANSCRIPT:""" + self.generate_language_specific_prompt() + self.generate_timestamp_prompt()
        prompt = prompt.format(transcript=transcript_raw,
                               format_instructions=parser.get_format_instructions())
        logger.info(prompt)
        res_content = self.chat_model.predict(prompt)
        res_content = self.english_stringfy_string(res_content)
        fixed_transcript = retry_parser.parse(res_content)
        fixed_transcript = fixed_transcript.dict()['FixedTranscript']
        return fixed_transcript

    def PP_document_segmentation(self, transcript):
        return self.paragraph_seg(transcript)

    def __call__(self, *args, **kwargs):
        transcript = kwargs.get('transcript')
        if not transcript:
            return ''
        transcript = self.PP_fix_asr_input(transcript)
        transcript = self.PP_document_segmentation(transcript)
        return transcript