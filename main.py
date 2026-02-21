# coding=utf-8
from modules.asr_utils import ASR
from modules.summarizer import TranscriptSummarizer, TranscriptPostProcessor

from pathlib import Path
import yaml
import json
from loguru import logger

LLM_CONFIG_PATH = Path(__file__).parent / 'configs' / 'llm_configs.yaml'
with open(LLM_CONFIG_PATH, 'r', encoding='utf-8') as f:
    configs = yaml.load(f, Loader=yaml.FullLoader)

LLM_API_KEY = configs.get('Zhipu', {}).get('account', {}).get('api-key')


class ChitChatAnalysis:
    def __init__(self):
        self.asr = ASR()
        self.postprocessor_ins = TranscriptPostProcessor(llm_api_key=LLM_API_KEY)
        self.summarizer_ins = TranscriptSummarizer(llm_api_key=LLM_API_KEY)
        self.current_batch_id = None
        self.batch_id_transcript = {}

    def cli_mode(self, wav_path, transcript=None, angles=None, chat_mode=False):
        if transcript:
            chitchat_transcript = transcript
        else:
            chitchat_transcript = self.asr(wavfile_path=wav_path, lang='zh')
            chitchat_transcript = self.postprocessor_ins(chitchat_transcript)
        logger.success(f"We got transcript from wav:\n{chitchat_transcript}")
        logger.info("Starts to auto analyze chitchat.")
        res = self.summarizer_ins.main(transcript=chitchat_transcript, additional_angles=angles)
        logger.success(json.dumps(res, indent=4, ensure_ascii=False))
        if chat_mode:
            while 1:
                question = input("请对上述文章提出你的问题：")
                res = self.summarizer_ins.general_answer_question(question)
                logger.success(res)

    def get_asr_result(self, wav_path):
        chitchat_transcript = self.asr(wavfile_path=wav_path, lang='zh')
        return chitchat_transcript

    def get_analysis(self, transcript, batch_id, angles=None):
        self.current_batch_id = batch_id
        self.summarizer_ins.transcript = transcript
        chitchat_transcript = self.summarizer_ins.transcript
        res = self.summarizer_ins.main(transcript=chitchat_transcript, additional_angles=angles)
        res['transcript'] = chitchat_transcript
        self.batch_id_transcript[batch_id] = chitchat_transcript
        logger.success(json.dumps(res, indent=4, ensure_ascii=False))
        return res

    # def get_analysis(self, wav_path, batch_id, angles=None, transcript=None):
    #     if self.current_batch_id != batch_id:
    #         self.summarizer_ins.clear_cache()
    #         self.current_batch_id = batch_id
    #     if transcript:
    #         self.summarizer_ins.clear_cache()
    #         self.current_batch_id = batch_id
    #         self.summarizer_ins.transcript = transcript
    #     if not self.summarizer_ins.transcript:
    #         chitchat_transcript = self.asr(wavfile_path=wav_path, lang='zh')
    #         logger.success(f"We got transcript from wav:\n{chitchat_transcript}")
    #         logger.info("Starts to auto analyze chitchat.")
    #     else:
    #         chitchat_transcript = self.summarizer_ins.transcript
    #     res = self.summarizer_ins.main(transcript=chitchat_transcript, additional_angles=angles)
    #     res['transcript'] = chitchat_transcript
    #     self.batch_id_transcript[batch_id] = chitchat_transcript
    #     logger.success(json.dumps(res, indent=4, ensure_ascii=False))
    #     return res

    def multiple_run_chat(self, question, batch_id, transcript=None):
        transcript = self.batch_id_transcript.get(batch_id) if not transcript else transcript
        res = self.summarizer_ins.general_answer_question(question, transcript)
        return res


if __name__ == "__main__":
    ins = ChitChatAnalysis()
    ins.cli_mode(r'W:\ccxi\auto_chitchat_analysis\src\demo_speech_2.wav',
                 # transcript='确实，有两种完全不同的看法，一种看法是认为，这个行业。产品技术的更新迭代非常快，就是企业要建立长久的竞争优势，非常困难。另外一种看法，就是说，这个行业里面的一个，很多产品形态，它有网络效益，其实企业可以建立很强的这个壁垒。这两种看法是网年效反的。您怎么看这个问题的？这两种？权：网东：有道理，但是。最有道理的一点，智联的模式都没有，都没有去说。这个互联网，最重要的是，真正的能站在用户的角落考虑问题，这才是他真正的臂垒，会得来好的汇报，就像你雪球一样，比，如果没有站在用户的角度来说，你尽量不可能生存，所以，这就是你的最大的优势，那我们再说一个行业，是说新能源这个行业，这个就是比较符合干摩车的产品，技术，不停地升级、点代，这个特征是比较明显的。那这个东西，对这个行业的长期的股东回报，它是怎么一种关系呢？绝大部分，这种产品，更异，新、换代、立案，最终带来回报，都是给了消费者，也不是给了股东，一，就是说，你认为这样的行业长期，其实股东回报是有限的，是这个意思吧？都有些，那你会投资这样的行业吗？商务年跟三、五十年，是不同的概念，那你的意思是说，你三、五年也许会投资，三、五十年就不会投资？那？当然，那么，你有办法，现在确定，现在是第一年，还是第三年的，第五年，现在可能刚开始，那么，你就认为，从三、五十年来说，这个行业没什么投资价值，是于什么？三、五十年。第一个，我不能评判，第二个，如果我从历史的角度来看，悲头的价子，用所有的技术、创已机，所有的企业，做到，最后，带来回报，都是消费者，这这件市场经济的，真正的、人类社会的，对，这个互联。',
                 chat_mode=True)
