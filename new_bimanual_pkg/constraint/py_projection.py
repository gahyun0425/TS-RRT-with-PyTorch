# PyTorch를 사용한 병렬 projection
# Newton_Raphson method
# q가 유효한지 판단해주는 함수
# edge 유효성 검사
# 손잡이를 양팔로 잡았다는 rigid 제약

import numpy as np
import pinocchio as pin
import torch
import pytorch_kinematics as pk

from typing import Tuple, Callable, List, Optional, Sequence
from moveit_msgs.msg import Constraints
from dataclasses import dataclass
from new_bimanual_pkg.constraint.constraint import is_state_valid
from new_bimanual_pkg.planning.linear_interpolation import linear_edge_samples

@dataclass
class PyConstraintProjec:
    # h(q) 제약식
    function: Callable[[np.ndarray], np.ndarray]

    # J(q) 자코비안
    jacobian: Callable[[np.ndarray], np.ndarray]
    
    # 허용 오차
    tol: float = 1e-6

    # 반복 횟수
    max_iters: int = 50

def _skew_batch(v: torch.Tensor) -> torch.Tensor:
    """
    v: (..., 3)
    return: (..., 3, 3)
    """
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    zeros = torch.zeros_like(vx)
    row0 = torch.stack([zeros, -vz, vy], dim=-1)
    row1 = torch.stack([vz, zeros, -vx], dim=-1)
    row2 = torch.stack([-vy, vx, zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)

def _adjoint_from_matrix(T: torch.Tensor) -> torch.Tensor:
    """
    T: (B, 4, 4)
    Ad(T): (B, 6, 6)
    """
    R = T[..., :3, :3]          # (B, 3, 3)
    p = T[..., :3, 3]           # (B, 3)
    px = _skew_batch(p)         # (B, 3, 3)
    zeros = torch.zeros_like(R) # (B, 3, 3)

    upper = torch.cat([R, px @ R], dim=-1)  # (B, 3, 6)
    lower = torch.cat([zeros, R], dim=-1)   # (B, 3, 6)
    Ad = torch.cat([upper, lower], dim=-2)  # (B, 6, 6)
    return Ad

def pot_grasp_projector_torch(
    chain_left: pk.SerialChain,
    chain_right: pk.SerialChain,
    ee_frame_l: str,
    ee_frame_r: str,
    idx_left: Sequence[Optional[int]],   
    idx_right: Sequence[Optional[int]],
    T_l_in_pot: pk.Transform3d,
    T_r_in_pot: pk.Transform3d,
    tol: float = 1.0,
    max_iters: int = 2000,
    device: str = "cuda",
) -> PyConstraintProjec:

    dev = torch.device(device)
    chain_left  = chain_left.to(dtype=torch.float32, device=dev)
    chain_right = chain_right.to(dtype=torch.float32, device=dev)
    T_l_in_pot  = T_l_in_pot.to(dtype=torch.float32, device=dev)
    T_r_in_pot  = T_r_in_pot.to(dtype=torch.float32, device=dev)

    idx_left  = list(idx_left)
    idx_right = list(idx_right)
    
    # global q 길이는 밖에서 넘겨줘도 되고, 여기서 최대값+1 로 잡아도 됨
    dof_total = max(
        [i for i in idx_left  if i is not None] +
        [i for i in idx_right if i is not None]
    ) + 1

    def _make_q_chain(q_t: torch.Tensor, idx_chain: Sequence[Optional[int]]) -> torch.Tensor:
        """
        q_t: (B, dof_total)
        idx_chain[k] = global index or None
        return: (B, n_chain)
        """
        B = q_t.shape[0]
        cols = []
        for gidx in idx_chain:
            if gidx is None:
                cols.append(torch.zeros(B, 1, dtype=q_t.dtype, device=q_t.device))
            else:
                cols.append(q_t[:, gidx:gidx+1])
        return torch.cat(cols, dim=-1)   # (B, n_chain)

    # ---------------- h(q) ----------------
    def h_batch(q_t: torch.Tensor) -> torch.Tensor:
        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)
        q_t = q_t.to(dev, dtype=torch.float32)

        qL_chain = _make_q_chain(q_t, idx_left)   # (B, n_chain_L)
        qR_chain = _make_q_chain(q_t, idx_right)  # (B, n_chain_R)

        fkL = chain_left.forward_kinematics(qL_chain, end_only=False)
        fkR = chain_right.forward_kinematics(qR_chain, end_only=False)

        T_wL: pk.Transform3d = fkL[ee_frame_l]
        T_wR: pk.Transform3d = fkR[ee_frame_r]

        T_pot_est     = T_wL.compose(T_l_in_pot.inverse())
        T_wR_expected = T_pot_est.compose(T_r_in_pot)

        m_R    = T_wR.get_matrix()
        m_Rexp = T_wR_expected.get_matrix()

        pos_R    = m_R[..., :3, 3]
        pos_Rexp = m_Rexp[..., :3, 3]

        err_pos = pos_R - pos_Rexp
        return 10.0 * err_pos

    # ---------------- J(q) ----------------
    def J_batch(q_t: torch.Tensor) -> torch.Tensor:
        if q_t.ndim == 1:
            q_t = q_t.unsqueeze(0)
        q_t = q_t.to(dev, dtype=torch.float32)
        B = q_t.shape[0]

        qL_chain = _make_q_chain(q_t, idx_left)
        qR_chain = _make_q_chain(q_t, idx_right)

        fkL = chain_left.forward_kinematics(qL_chain, end_only=False)
        fkR = chain_right.forward_kinematics(qR_chain, end_only=False)

        T_wL: pk.Transform3d = fkL[ee_frame_l]
        T_wR: pk.Transform3d = fkR[ee_frame_r]

        T_pot_est     = T_wL.compose(T_l_in_pot.inverse())
        T_wR_expected = T_pot_est.compose(T_r_in_pot)

        T_rel     = T_wR_expected.compose(T_wL.inverse())
        T_rel_mat = T_rel.get_matrix()
        Ad = _adjoint_from_matrix(T_rel_mat)  # (B,6,6)

        JL_full = chain_left.jacobian(qL_chain)   # (B,6,n_chain_L)
        JR_full = chain_right.jacobian(qR_chain)  # (B,6,n_chain_R)

        # 오른손 기대 pose의 왼팔에 대한 Jacobian
        Jexp_from_L = torch.einsum("bij,bjk->bik", Ad, JL_full)  # (B,6,n_chain_L)

        J_full = torch.zeros(B, 3, dof_total, dtype=torch.float32, device=dev)

        # 왼팔: chain 열 → global 열로 scatter
        for k, gidx in enumerate(idx_left):
            if gidx is None:
                continue  # 제어하지 않는 조인트
            J_full[:, :, gidx] += -Jexp_from_L[:, :3, k]

        # 오른팔
        for k, gidx in enumerate(idx_right):
            if gidx is None:
                continue
            J_full[:, :, gidx] += JR_full[:, :3, k]

        return J_full

    def h_np(q_np: np.ndarray) -> np.ndarray:
        q_t = torch.from_numpy(np.asarray(q_np, dtype=np.float32))
        return h_batch(q_t).squeeze(0).detach().cpu().numpy()

    def J_np(q_np: np.ndarray) -> np.ndarray:
        q_t = torch.from_numpy(np.asarray(q_np, dtype=np.float32))
        return J_batch(q_t).squeeze(0).detach().cpu().numpy()

    proj = PyConstraintProjec(
        function=h_np,
        jacobian=J_np,
        tol=tol,
        max_iters=max_iters,
    )
    proj.function_batch = h_batch
    proj.jacobian_batch = J_batch
    proj.device = dev
    return proj



# Newton-Raphson
def projection_newton(q_in: np.ndarray,
                      proj: PyConstraintProjec,
                      lb: np.ndarray,
                      ub: np.ndarray) -> Tuple[np.ndarray, bool]:
    
    q = np.asarray(q_in, float).copy()
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)

    for _ in range(max(1, proj.max_iters)):
        # h(q) 계산. q가 제약에서 얼마나 벗어났는지 (오차)를 계산하는 단계
        h = np.atleast_1d(proj.function(q)).astype(float)

        # 제약 위반 정도 -> 오차가 충분히 작으면 성공 종료
        if np.linalg.norm(h) <= proj.tol:
            return np.clip(q, lb, ub), True
        
        # J(q) 계산. 제약식이 q에 어떻게 민감한지(기울기)를 가져오는 단계.
        J = np.asarray(proj.jacobian(q), float)
        if J.ndim != 2:
            raise ValueError("jacobian(q) must be 2-D (m x N)")
        
        # 선형 대수 관련 에러가 발생하면 except로
        try:
            # pseudo-inverse 사용
            J_pinv = np.linalg.pinv(J)
            dq = - J_pinv @ h

        # 선형대수 에러 발생 시 q와 false 반환
        except np.linalg.LinAlgError:
            return q, False
        
        # 각 관절값 클리핑
        q = np.clip(q + dq, lb, ub)

    # 루프가 끝난 후 최종 판정 True or False
    # 마지막 q에서 제약 위반량 h(q)를 배열 형태로 뽑음
    h_final = np.atleast_1d(proj.function(q)).astype(float)
    # 최종 q, 성공 여부를 한 번에 돌려주는 라인
    return np.clip(q, lb, ub), (np.linalg.norm(h_final) <= proj.tol)

def projection_newton_path_torch(
    path: np.ndarray,
    proj: PyConstraintProjec,
    lb: np.ndarray,
    ub: np.ndarray,
    device: Optional[str] = None,
):
    """
    path: (N, dof) numpy
    proj: ConstraintProjec (function_batch, jacobian_batch를 가진다고 가정)
    lb, ub: (dof,) numpy
    return: (q_proj (N, dof) numpy, success_mask (N,) bool)
    """
    import torch

    # 1) proj에 device가 달려 있으면 우선 사용
    if device is None and hasattr(proj, "device"):
        device = proj.device
    # 2) 그래도 없으면 기존 로직
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # float32 사용
    q    = torch.as_tensor(path, dtype=torch.float32, device=device)  # (N, dof)
    lb_t = torch.as_tensor(lb,   dtype=torch.float32, device=device)
    ub_t = torch.as_tensor(ub,   dtype=torch.float32, device=device)

    print("[projection_newton_path_torch] q.device:", q.device)
    print("[projection_newton_path_torch] using device:", device)

    N, dof = q.shape
    tol = float(proj.tol)
    max_iters = max(1, int(proj.max_iters))

    active  = torch.ones(N, dtype=torch.bool, device=device)   # 아직 수렴 안 한 점들
    success = torch.zeros(N, dtype=torch.bool, device=device) # 최종 성공 여부
    iter_cnt = 0
    for _ in range(max_iters):
        iter_cnt += 1
        if not active.any():
            break

        print("[projection_newton_path_torch] newton iters:", iter_cnt)

        # 현재 active한 애들만 뽑음
        idx_active = torch.nonzero(active, as_tuple=False).squeeze(1)  # (Na,)
        q_act = q[idx_active]                                          # (Na, dof)

        # 이 iteration에서 한 번만 h 계산
        h_all = proj.function_batch(q_act)                             # (Na, m)
        norms = torch.linalg.norm(h_all, dim=1)                        # (Na,)

        conv_local = norms <= tol        # (Na,) 이번 iteration에 수렴한 애들
        remain_local = ~conv_local       # (Na,) 아직 안 수렴한 애들

        # 수렴한 샘플들 success 처리 & active false
        if conv_local.any():
            idx_conv_global = idx_active[conv_local]   # (Nc,)
            success[idx_conv_global] = True
            active[idx_conv_global]  = False

        # 남은 애가 없으면 끝
        if not remain_local.any():
            break

        # 아직도 active인 애들만 뽑아서 Newton step
        idx_remain_global = idx_active[remain_local]   # (Nr,)
        q_rem = q_act[remain_local]                    # (Nr, dof)
        h_rem = h_all[remain_local]                    # (Nr, m)

        J_rem = proj.jacobian_batch(q_rem)             # (Nr, m, dof)

        # batched pseudo-inverse: (Nr, dof, m)
        J_pinv = torch.linalg.pinv(J_rem)
        dq = -torch.matmul(J_pinv, h_rem.unsqueeze(-1)).squeeze(-1)  # (Nr, dof)

        q_new = q_rem + dq
        q_new = torch.max(torch.min(q_new, ub_t), lb_t)      # joint limit clip

        # global q에 반영
        q[idx_remain_global] = q_new

    # 마지막 residual로 한 번 더 success 체크 (안전용)
    h_final = proj.function_batch(q)
    norms_final = torch.linalg.norm(h_final, dim=1)
    success = norms_final <= tol

    return (
        q.detach().cpu().numpy(),
        success.detach().cpu().numpy().astype(bool),
    )


# q 유효성 검사 함수
def validity(joint_names: List[str],
             lb: np.ndarray,
             ub: np.ndarray,
             group_name: str,
             constraints: Optional[Constraints], # constraint 일 때만 적용 가능
             timeout: float = 2.0) -> Callable[[np.ndarray], bool]:
    
    def _valid(q: np.ndarray) -> bool:
        return is_state_valid(q, joint_names, lb, ub, group_name, timeout, constraints)
    return _valid

# edge 유효성 검사: 선형보간 + projection + collision detection
def check_edge(q_from: np.ndarray,
               q_to: np.ndarray,
               validity: Callable[[np.ndarray], bool],
               step: float = 0.05,
               projector: Optional[PyConstraintProjec] = None,
               lb: Optional[np.ndarray] = None,
               ub: Optional[np.ndarray] = None
               ) -> Tuple[bool, List[np.ndarray]]:
    
    q_from = np.asarray(q_from, float)
    q_to = np.asarray(q_to, float)

    # 시작점 포함해서 경로 저장
    path: List[np.ndarray] = [q_from.copy()]

   # q_from과 q_to가 사실상 같으면: q_to만 검사하고 종료
    if float(np.linalg.norm(q_to - q_from)) <= 1e-9:
        ok = validity(q_to)
        if ok:
            path.append(q_to.copy())
        return ok, path

    # linear_edge_samples가 qa 제외, qb 포함 샘플을 넘겨줌
    for q_lin in linear_edge_samples(q_from, q_to, res=step):
        q_lin = np.asarray(q_lin, float)

        # projection이 주어졌을 때
        if projector is not None:
            if lb is None or ub is None:
                raise ValueError("lb/ub 비어있음")
            
            # newton method 사용 -> true, false 반환
            q_proj, ok = projection_newton(q_lin, projector, lb, ub)
            print("iter proj:", np.linalg.norm(projector.function(q_proj)), "ok?", ok)

            # projection에 실패했다면
            if not ok:
                # false 반환
                return False, path
            
            # projection에 성공 시 실제 유효성 검사 q = q_proj
            q_chk = q_proj
        else:
            # projector를 사용하지 않은 경우 선형 보간한 값 그대로 사용
            q_chk = q_lin

        # projection 된 q가 제약에 만족하는지 확인
        if not validity(q_chk):
            return False, path
        
        # 만족 시 path에 추가 후 계속 진행
        path.append(q_chk)

    return True, path