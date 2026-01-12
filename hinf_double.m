clear
filename = 'C:\Users\jovans\Documents\MATLAB\redfs3.mat';
%filename1 = 'C:\Users\jovans\Documents\MATLAB\redfs31.mat';
load(filename);
G=ss(A,B,C,D);
[n,m]=size(B);
p=size(C,1);


red=12;

alpha=10.5999;   % 10.5999; n1=n2=4
w1=1;
w2=2;
w3=8;
w4=9;
n1=4;
n2=4;
K=(n1+n2)*2*m;

[p_opt, L] = solve_minimax_symmetric(n1, n2, w1, w2, w3, w4, alpha)

% test matrices
%A=[1, 2 1 0; -3 0 -1 1; 2 0 1 2; -1 -1 2 2];
%B=[2, 1; 0, -1; 3, 1; 2 1];
%C=[0, -1 0 2; 2, 1 1 0; -1, 0, 2 -2];
%D=[1, -1; -2, 2; 2 -1];
%e=real(eig(A));
%A=A-max(e)*eye(4)-0.5;
%G=ss(A,B,C,D);

[AA,BB,CC,DD,F] = formAC(p_opt, alpha, G);
%U=dss(AA,BB,CC,DD,F);
U=trun(red,AA,BB,CC,DD,F);

%[AAr,BBr,CCr,DDr]=ssdata(U);
%UUr=ss(AAr,BBr,CCr,DDr);
%UUr=balreal(UUr);
[AA,BB,CC,DD]=ssdata(G-U);

%Gredpom=balred(G,red, 'FreqIntervals', [w1,w2;w3,w4], 'StateElimMethod', 'truncate');
%[AA,BB,CC,DD]=ssdata(Gredpom-G);


%[x_min, nor, N_final] = global_max(AA,BB,CC,DD,1,2,8,9,3,1e-4,false);
%nor



% Intervals
N = 100;   % resolution
nn=size(AA,1);

I = eye(nn);
f_obj = @(x) norm(DD + CC*((1j*x*I - AA)\BB), 2);

% Sample points
xs12 = linspace(w1,w2,N);
xs34 = linspace(w3,w4,N);

f12 = arrayfun(f_obj,xs12);
f34 = arrayfun(f_obj,xs34);

% Find maxima
[f_max_12, idx12] = max(f12);
[f_max_34, idx34] = max(f34);

% Endpoints
xs_endpoints = [w1,w2,w3,w4];
f_endpoints = arrayfun(f_obj,xs_endpoints);

% Global comparison
[f_max, idx] = max([f_max_12,f_max_34,f_endpoints]);
xs_all = [xs12(idx12), xs34(idx34), xs_endpoints];
x_max = xs_all(idx);

fprintf('Global maximum at x = %.6f with value %.6e\n', x_max, f_max);

% Plot separately
figure;
subplot(1,2,1);
plot(xs12,f12,'k-','LineWidth',1.5); hold on;
xlabel('Frequency (rad/sec)'); 
grid on;

subplot(1,2,2);
plot(xs34,f34,'k-','LineWidth',1.5); hold on;
xlabel('Frequency (rad/sec)'); 
%ylabel('f(x)');
%title(sprintf('[x3,x4], N=%d',N));
grid on;

%sgtitle('Spectral norm function landscape (global maximum)');












function [p_opt, L] = solve_minimax_symmetric(n1, n2, w1, w2, w3, w4, alpha)
    % Inputs: n1, n2 (n1+n2=n), Intervals [w1, w2] and [w3, w4], and alpha
    
    % Initial guess: n1 nodes in Band 1, n2 nodes in Band 2
    p0 = [linspace(w1+0.1, w2-0.1, n1), linspace(w3+0.1, w4-0.1, n2)];
    
    % Optimization
    options = optimset('Display','iter','TolX',1e-10,'TolFun',1e-10,'MaxFunEvals',5000);
    [p_opt, ~] = fminsearch(@(p) max_error(p, w1, w2, w3, w4, alpha), p0, options);
    
    % Final Calculation for L1 and L2
    v1 = linspace(w1, w2, 2000);
    v2 = linspace(w3, w4, 2000);
    R1 = calculate_R_correct(v1, p_opt, alpha);
    R2 = calculate_R_correct(v2, p_opt, alpha);
    
    L1 = max(R1);
    L2 = max(R2);
    L = max(L1, L2);
    
    fprintf('\n--- Final Verification ---\n');
    fprintf('Max Ripple Band 1 (L1): %.8e\n', L1);
    fprintf('Max Ripple Band 2 (L2): %.8e\n', L2);
    fprintf('Delta (L1-L2): %.8e\n', abs(L1-L2));

    % Plotting the results
    %figure('Color', 'w');
    %subplot(2,1,1);
    %hold on;
    %plot(v1, R1, 'b', 'LineWidth', 1.5);
    %plot(v2, R2, 'r', 'LineWidth', 1.5);
    %yline(L, '--k', ['L = ', num2str(L, '%.4e')]);
    %title(['Minimax Response (alpha = ', num2str(alpha), ')']);
    %ylabel('R(v)'); grid on;
    %legend('Band 1', 'Band 2');

    %subplot(2,1,2);
    %semilogy([v1, v2], [R1, R2], 'k');
    %ylabel('Log R(v)'); xlabel('Frequency (v)');
    %grid on;
end

function err = max_error(p, w1, w2, w3, w4, alpha)
    v = [linspace(w1, w2, 500), linspace(w3, w4, 500)];
    R_vals = calculate_R_correct(v, p, alpha);
    err = max(R_vals);
end

function R = calculate_R_correct(v, p, alpha)
    R = ones(size(v));
    for k = 1:length(p)
        % Correct symmetric term: (v-pk)^2 / ((v-pk)^2 + 4a^2) * (v+pk)^2 / ((v+pk)^2 + 4a^2)
        num = (v.^2 - p(k)^2).^2;
        den = ((v - p(k)).^2 + 4*alpha^2) .* ((v + p(k)).^2 + 4*alpha^2);
        R = R .* (num ./ den);
    end
end

function [AA,BB,CC,DD,F] = formAC(x, alpha, G)
    % x     : vector of n real numbers
    % alpha : real scalar
    % m     : integer (number of blocks)
    % G RM to be approximated
    
    [A,B,C,D]=ssdata(G);
    [n,m]=size(B);
    p=size(C,1);
    
    k=size(x,2);
    
    % 1. Construct the z vector of length 2n
    % z(2i-1) = alpha - j*x_i
    % z(2i)   = alpha + j*x_i
    
    z = zeros(1, 2*k);
    z(1:2:end) = alpha - 1i * x;
    z(2:2:end) = alpha + 1i * x;

    omega = zeros(1, 2*k);
    omega(1:2:end) =  -  x;
    omega(2:2:end) =   x;
    
    % 2. Define the base matrices A and C
    % A is a diagonal matrix of size 2n x 2n
    Apom = diag(z);
    
    % C is a row vector of 2n ones
    Cpom = ones(1, 2*k);

    % 3. Create block diagonal matrices gA and gB
    % we use kron(eye(m), Matrix) to repeat the blocks along the diagonal
    Api = kron(eye(m), Apom);
    Cm = kron(eye(m), Cpom);
    
    Cp=zeros(p,2*k*m);
    %Cp=[];
    I=eye(m);
 
    for h=1:m
        i=1;
         while 1     
            Cp(:,i+(h-1)*2*k)=(D+(C/(1i*omega(i)*eye(n)-A))*B)*I(:,h);    
            Cp(:,i+(h-1)*2*k+1)=conj(Cp(:,i+(h-1)*2*k));
            i=i+2;
            if i>2*k
                break
            end
         end
    end
    
    T0=(1/sqrt(2))*[1 -j; 1 j];
    T = kron(eye(k*m), T0);
    
    Api=real(T'*Api*T);
    Cm=Cm*T;
    Cp=Cp*T;
    
 F=lyap(Api',-Cm'*Cm);

AA=-Api'*F-alpha*F;

V=zeros(p,m); % D-(C/A)*B; % 

CC=(Cp-V*Cm);
BB=Cm';
DD=V; % (AA,BB,CC,DD,F) unreduced model (interpolant)
 

%N=300;
%dom=10/N;
%for i=1:N
%    om(i)=i*dom;
%    U1=DD+CC*(1i*F*om(i)-AA)^(-1)*BB;
%    U2=D+C*(1i*eye(n)*om(i)-A)^(-1)*B;
%    Er(i)=norm(U1-U2);
%    plot(om,Er);   
%end


end


function U=trun(red,AA,BB,CC,DD,F)
% truncation 
K=size(F,1);


[VV,E]=eig(F);
[VV,E]=ordmin(VV,E);
Apom=VV'*(AA)*VV;
A11=Apom(1:K-red,1:K-red);
A12=Apom(1:K-red,K-red+1:K);
A21=Apom(K-red+1:K,1:K-red);
A22=Apom(K-red+1:K,K-red+1:K);
Bpom=VV'*BB;
B1=Bpom(1:K-red,:);
B2=Bpom(K-red+1:K,:);
Cpom=CC*VV;
C1=Cpom(:,1:K-red);
C2=Cpom(:,K-red+1:K);

XL=linsolve(A11,A12);
YL=linsolve(A11,B1);
hA=A22-A21*XL;
hB=B2-A21*YL;
hC=C2-C1*XL;
hD=DD-C1*YL;

hE=E(K-red+1:K,K-red+1:K);
U=dss(hA,hB,hC,hD,hE);

end

function [UU,DD]=ordmin(U,D)
[n,n1]=size(D);
for j=1:n
    p(j)=D(j,j);
end

for i=1:n
    for j=i+1:n
    
    if real(p(i)-p(j))>0
        a=p(i);
        p(i)=p(j);
        p(j)=a;
        a=U(:,i);
        U(:,i)=U(:,j);
        U(:,j)=a;
    end
    end
end
UU=U;
DD=zeros(n,n);
for j=1:n
    DD(j,j)=p(j);
end
end