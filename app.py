import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

st.title("AI 데이터 자동 전처리 사이트")

uploaded_file = st.file_uploader(
    "CSV 파일 업로드",
    type=["csv"]
)

if uploaded_file is not None:

    # CSV 읽기
    df = pd.read_csv(uploaded_file)

    st.write("원본 데이터")
    st.dataframe(df.head())

    if st.button("전처리 시작"):

        # 전처리 전 데이터 개수
        before_count = len(df)

        # 결측치 제거
        df = df.dropna()

        # 숫자형 데이터만 선택
        numeric_df = df.select_dtypes(include=['number'])

        # 이상치 탐지 모델
        model = IsolationForest(
            contamination=0.05,
            random_state=42
        )

        pred = model.fit_predict(numeric_df)

        # 정상 데이터만 선택
        df_cleaned = df[pred == 1]

        # 전처리 후 데이터 개수
        after_count = len(df_cleaned)

        # 제거된 데이터 개수
        removed_count = before_count - after_count

        st.success("전처리 완료!")

        # 개수 출력
        st.write(f"전처리 전 데이터 개수: {before_count}")
        st.write(f"전처리 후 데이터 개수: {after_count}")
        st.write(f"삭제된 데이터 개수: {removed_count}")

        st.write("전처리 후 데이터")
        st.dataframe(df_cleaned.head())

        # CSV 다운로드
        csv = df_cleaned.to_csv(index=False)

        st.download_button(
            label="CSV 다운로드",
            data=csv,
            file_name="cleaned_data.csv",
            mime="text/csv"
        )