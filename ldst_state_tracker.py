
# - LDSTによる対話状態推定
# - 過去の発話・応答履歴を保持し、最新の発話から**「ユーザーの状態（目的・理解度など）」を推定**するためのプロンプトを生成。



class LDSTStateTracker:
    def __init__(self, llm_model):
        self.llm = llm_model
        self.dialogue_history = []

    #add_turn()：履歴に追加
    def add_turn(self, user_input, assistant_response):
        self.dialogue_history.append({
            "user": user_input,
            "assistant": assistant_response
        })

    #get_prompt()：直近の履歴＋現在の発話から状態推定用の入力を作成
    def get_prompt(self, latest_user_input):
        history_text = "\n".join([
            f"ユーザー: {turn['user']}\nアシスタント: {turn['assistant']}"
            for turn in self.dialogue_history[-3:]
        ])
        return (
            f"以下はユーザーとアシスタントの対話履歴です。\n"
            f"{history_text}\n"
            f"最新のユーザー発話: {latest_user_input}\n"
            f"この対話からユーザーの意図や現在の状態（スロット、目的、話題など）を推定してください。またユーザが小中学生だと感じたら理解度スコア”低”、高校、大学生だと感じたら理解度スコア”中”、専門家だと感じたら理解度スコア”高”にしてください。\n"
            f"状態:"
        )

    #predict_state()：LLMを呼び出して状態予測（実際の推定はLLMに任せる）
    def predict_state(self, latest_user_input):
        prompt = self.get_prompt(latest_user_input)
        return self.llm.generate_state(prompt)  # LLMでstateを自然言語で出力
    
    def clear(self):
        self.dialogue_history = []

    def update_last_output(self, assistant_output):
        if self.dialogue_history:
            self.dialogue_history[-1]["assistant"] = assistant_output
        else:
            print("⚠️ 履歴が空なので応答を更新できません")

