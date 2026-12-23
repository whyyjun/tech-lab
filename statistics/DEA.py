# < DEA(Data Envelopment Analysis) 자료포락분석 >
# 상대적 효율성 평가 방법으로, 비슷한 일을 하는 단위(DMU)를 비교할 때 쓴다.
    # 인력, 예산 같은 투입 대비 환자 수, 매출 같은 산출을 따진다.
    # 성과가 가장 좋은 곳들을 이어 "효율성 프런티어"를 만든다. > 이곳을 효율성 1(100%)로 봄
    # CCR: 규모수익불변으로 가정 / BCC: 규모수익가변으로 가정


import numpy as np
import pandas as pd
from scipy.optimize import linprog

# ===== 설정: 자신의 데이터에 맞게 수정 =====
CSV_PATH = None       # CSV 파일 경로. None이면 아래의 예제 데이터를 사용
DMU_COL = "DMU"       # DMU 이름이 들어 있는 열
INPUTS = ["x1"]       # 투입변수 열 이름 목록 (여러 개 가능)
OUTPUTS = ["y1"]      # 산출변수 열 이름 목록 (여러 개 가능)
VRS = True            # True면 BCC(규모수익가변), False면 CCR(규모수익불변)
TOL = 1e-9            # 소수 계산의 미세한 오차를 같다고 보는 허용치


def dea(df, inputs, outputs, dmu_col, orientation="input", vrs=True):
    if orientation not in ("input", "output"):               # 지향 이름을 잘못 쓴 경우를 걸러냄
        raise ValueError("orientation은 'input' 또는 'output'이어야 합니다.")
    if not inputs or not outputs:                             # 투입·산출 열이 하나 이상인지 확인
        raise ValueError("투입변수와 산출변수를 각각 하나 이상 지정해야 합니다.")
    X = df[inputs].to_numpy(float)                            # 투입 열을 실수 배열로 변환 (행=DMU, 열=투입)
    Y = df[outputs].to_numpy(float)                           # 산출 열도 같은 방식으로 변환
    if len(df) == 0 or not (np.isfinite(X).all() and np.isfinite(Y).all()
                            and (X > 0).all() and (Y > 0).all()):
        raise ValueError("투입·산출은 결측 없는 양수여야 합니다.")
    names = df[dmu_col].to_numpy()                            # DMU 이름 배열
    n = len(df)
    rows = []                                                 # DMU별 결과를 차례로 모을 빈 목록

    for o in range(n):                                        # DMU를 하나씩 평가대상 o로 지정
        if orientation == "input":                            # --- 투입지향: 산출을 유지하며 투입을 줄임 ---
            c = np.r_[1.0, np.zeros(n)]                       # 목적함수: 효율성 θ를 최소화
            A_ub = np.block([
                [-X[o][:, None], X.T],                        # 가상 DMU의 투입 ≤ θ × 평가 DMU 투입
                [np.zeros((Y.shape[1], 1)), -Y.T]             # 가상 DMU의 산출 ≥ 평가 DMU 산출
            ])
            b_ub = np.r_[np.zeros(X.shape[1]), -Y[o]]
            bounds = [(0, None)] + [(0, None)] * n            # θ와 혼합비율 λ는 0 이상
        else:                                                  # --- 산출지향: 투입을 유지하며 산출을 늘림 ---
            c = np.r_[-1.0, np.zeros(n)]                      # -φ 최소화는 φ 최대화와 같음
            A_ub = np.block([
                [np.zeros((X.shape[1], 1)), X.T],             # 가상 DMU의 투입 ≤ 평가 DMU 투입
                [Y[o][:, None], -Y.T]                         # φ × 평가 DMU 산출 ≤ 가상 DMU 산출
            ])
            b_ub = np.r_[X[o], np.zeros(Y.shape[1])]
            bounds = [(0, None)] + [(0, None)] * n            # φ와 혼합비율 λ는 0 이상

        A_eq = [[0.0] + [1.0] * n] if vrs else None           # BCC는 혼합비율의 합을 1로 제한
        b_eq = [1.0] if vrs else None
        result = linprog(c, A_ub=A_ub, b_ub=b_ub,
                         A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        if not result.success:                                # 최적해를 구하지 못한 경우 이유를 알림
            raise RuntimeError(f"{names[o]} DMU의 DEA 계산 실패: {result.message}")

        score = result.x[0] if orientation == "input" else -result.x[0]
        lam = result.x[1:]                                     # 가상 DMU 구성에 사용된 혼합비율
        if orientation == "input":
            in_slack = score * X[o] - lam @ X                  # 방사형 감축 후 추가로 줄일 수 있는 투입
            out_slack = lam @ Y - Y[o]                         # 목표 산출보다 더 늘어난 산출
        else:
            in_slack = X[o] - lam @ X                         # 평가 DMU보다 적게 사용한 투입
            out_slack = lam @ Y - score * Y[o]                # 방사형 확장 후 추가로 늘어난 산출

        row = {dmu_col: names[o], "efficiency": score,       # 효율성 점수와 DMU 이름
               "reference": names[int(np.argmax(lam))],      # 혼합비율이 가장 큰 참조 DMU
               "radial_efficient": bool(abs(score - 1) <= TOL)}  # 방사형 점수가 1이면 True
        for i, col in enumerate(inputs):                       # 투입 여유분을 열별로 저장
            row[f"slack_{col}"] = max(in_slack[i], 0.0)       # 음수 계산 오차는 0 처리
        for i, col in enumerate(outputs):                      # 산출 여유분도 열별로 저장
            row[f"slack_{col}"] = max(out_slack[i], 0.0)
        rows.append(row)                                       # 목록 끝에 결과 추가
    return pd.DataFrame(rows)                                  # 목록을 표로 바꿔 반환


if __name__ == "__main__":                                   # 이 파일을 직접 실행할 때만 아래가 동작
    if CSV_PATH:                                               # 경로를 지정했으면
        data = pd.read_csv(CSV_PATH)                           # CSV 파일 읽기
    else:                                                      # 아니면 A, B, C 예제 생성
        data = pd.DataFrame({"DMU": list("ABC"), "x1": [2, 4, 5], "y1": [2, 5, 4]})

    for side in ("input", "output"):                         # 두 지향을 차례로 분석
        result = dea(data, INPUTS, OUTPUTS, DMU_COL, side, VRS)  # 위에서 만든 DEA 함수 호출
        print(f"\n[{side}-oriented]\n{result.round(4).to_string(index=False)}")
        result.to_csv(f"dea_{side}.csv", index=False, encoding="utf-8-sig")  # 엑셀 한글 깨짐 방지
