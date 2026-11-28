function R = ZoeppritzRpp(a1, b1, r1, a2, b2, r2, p)
% ZOEPPRITZRPP  Exact PP reflection coefficient of a plane P wave incident
% from medium 1 on medium 2 (Aki & Richards 2002, eq. 5.40), used here as an
% independent check of ReflectivityForward. p: horizontal slowness.
ci1 = sqrt(1/a1^2 - p^2)*a1;  ci2 = sqrt(1/a2^2 - p^2)*a2;    % cos(i1), cos(i2)
cj1 = sqrt(1/b1^2 - p^2)*b1;  cj2 = sqrt(1/b2^2 - p^2)*b2;    % cos(j1), cos(j2)
a = r2*(1 - 2*b2^2*p^2) - r1*(1 - 2*b1^2*p^2);
b = r2*(1 - 2*b2^2*p^2) + 2*r1*b1^2*p^2;
c = r1*(1 - 2*b1^2*p^2) + 2*r2*b2^2*p^2;
d = 2*(r2*b2^2 - r1*b1^2);
E = b*ci1/a1 + c*ci2/a2;
F = b*cj1/b1 + c*cj2/b2;
G = a - d*(ci1/a1)*(cj2/b2);
H = a - d*(ci2/a2)*(cj1/b1);
D = E*F + G*H*p^2;
R = ((b*ci1/a1 - c*ci2/a2)*F - (a + d*(ci1/a1)*(cj2/b2))*H*p^2)/D;
end
