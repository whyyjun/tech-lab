# < FDH(Free Disposal Hull) 자유처분포락 > 
# 의사결정단위(DMU)의 상대적 효율성을 측정하는 비모수적 방법
# <-> DEA와 비슷하지만 볼록성 가정x (실제로 존재하는 DMU와만 비교)

# 투입지향: 산출을 유지하며 투입을 얼마나 줄일 수 있는가
# 산출지향: 투입을 늘리지 않고 산출을 얼마나 늘릴 수 있는가

# DMU: 보통 한 행을 DMU하나로 본다. 
# DMU끼리는 같은 종류의 일을 하고 같은 투입,산출로 측정할 수 있어야 비교의미가 있다.
# ex) 각 병원과 각 학교를 섞어서 분석하면 안된다.


import numpy as np    
import pandas as pd   

# ===== 설정: 자신의 데이터에 맞게 수정 =====
CSV_PATH = None       # CSV 파일 경로. None이면 아래의 예제 데이터를 사용
DMU_COL = "DMU"       # DMU 이름이 들어 있는 열
INPUTS = ["x1"]       # 투입변수 열 이름 목록 (여러 개 가능)
OUTPUTS = ["y1"]      # 산출변수 열 이름 목록 (여러 개 가능)
TOL = 1e-9            # 소수 계산의 미세한 오차를 같다고 보는 허용치


def fdh(df, inputs, outputs, dmu_col, orientation="input"): 
    if orientation not in ("input", "output"):               # 지향 이름을 잘못 쓴 경우를 걸러냄
        raise ValueError("orientation은 'input' 또는 'output'")  # raise: 오류를 내고 중단
    X = df[inputs].to_numpy(float)       # to_numpy: 투입 열을 실수 배열로 변환 (행=DMU, 열=투입)
    Y = df[outputs].to_numpy(float)      # 산출 열도 같은 방식으로 변환
    if not (np.isfinite(X).all() and np.isfinite(Y).all()    # isfinite: 결측·무한대가 없는지, all: 전부 참인지
            and (X > 0).all() and (Y > 0).all()):            # 비율을 계산하므로 모두 양수여야 함
        raise ValueError("투입·산출은 결측 없는 양수여야 합니다.")
    names = df[dmu_col].to_numpy()       # DMU 이름 배열

    rows = []                            # DMU별 결과를 차례로 모을 빈 목록
    for o in range(len(df)):             # range(len(df)): DMU를 하나씩 평가대상 o로 지정
        if orientation == "input":       # --- 투입지향 ---
            peers = np.where((Y >= Y[o]).all(axis=1))[0]     # where: 모든 산출이 o 이상인 DMU의 행 번호 (자기 자신 포함)
            scores = (X[peers] / X[o]).max(axis=1)           # 후보별 투입비율 중 최댓값 (axis=1: 행 방향으로 비교)
            best = scores.min()                              # min: 그중 가장 작은 값이 효율성 θ
            in_slack = best * X[o] - X[peers]                # θ만큼 줄인 뒤에도 더 줄일 수 있는 투입
            out_slack = Y[peers] - Y[o]                      # 더 늘릴 수 있는 산출
        else:                            # --- 산출지향 ---
            peers = np.where((X <= X[o]).all(axis=1))[0]     # 모든 투입이 o 이하인 DMU
            scores = (Y[peers] / Y[o]).min(axis=1)           # 후보별 산출비율 중 최솟값
            best = scores.max()                              # max: 그중 가장 큰 값이 효율성 φ
            in_slack = X[o] - X[peers]                       # 더 줄일 수 있는 투입
            out_slack = Y[peers] - best * Y[o]               # φ만큼 늘린 뒤에도 더 늘릴 수 있는 산출

        # 점수가 같은 후보가 여럿이면, 여유분이 가장 큰 DMU를 참조대상으로 선택
        total = (in_slack / X[o]).sum(axis=1) + (out_slack / Y[o]).sum(axis=1)  # sum: 단위를 없앤 여유분의 합
        total[np.abs(scores - best) > TOL] = -np.inf         # abs: 차이의 절댓값. 최적 점수가 아닌 후보는 제외
        k = total.argmax()                                   # argmax: 가장 큰 값의 위치 번호

        row = {dmu_col: names[o], "efficiency": best,        # 딕셔너리 {열이름: 값} 형태의 결과 한 줄
               "reference": names[peers[k]],                 # 참조대상(벤치마크) 이름
               "radial_efficient": bool(abs(best - 1) <= TOL)}  # 점수가 1이면 True
        for i, c in enumerate(inputs):                       # enumerate: 번호 i와 변수명 c를 함께 꺼냄
            row[f"slack_{c}"] = max(in_slack[k, i], 0.0)     # f"...": 변수명을 넣은 문자열. 음수 오차는 0 처리
        for r, c in enumerate(outputs):                      # 산출 여유분도 같은 방식으로 저장
            row[f"slack_{c}"] = max(out_slack[k, r], 0.0)
        rows.append(row)                                     # append: 목록 끝에 결과 추가
    return pd.DataFrame(rows)                                # 목록을 표로 바꿔 반환


if __name__ == "__main__":               # 이 파일을 직접 실행할 때만 아래가 동작
    if CSV_PATH:                         # 경로를 지정했으면
        data = pd.read_csv(CSV_PATH)     # read_csv: CSV 파일 읽기
    else:                                # 아니면 A, B, C 예제 생성
        data = pd.DataFrame({"DMU": list("ABC"), "x1": [2, 4, 5], "y1": [2, 5, 4]})

    for side in ("input", "output"):     # 두 지향을 차례로 분석
        result = fdh(data, INPUTS, OUTPUTS, DMU_COL, side)   # 위에서 만든 함수 호출
        print(f"\n[{side}-oriented]\n{result.round(4).to_string(index=False)}")   # round: 소수 4자리, to_string: 행번호 없이 출력
        result.to_csv(f"fdh_{side}.csv", index=False, encoding="utf-8-sig")       # to_csv: 저장 (utf-8-sig: 엑셀 한글 깨짐 방지)