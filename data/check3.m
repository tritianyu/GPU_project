function mpc = check3
% Three-bus validation case. Only the path 30--10--20 is in service.
% Bus 10 is the reference. The two retained angles have derivatives
% 1/0.1 and 1/0.2 at unit voltage and equal angles.
mpc.version = '2';
mpc.baseMVA = 100;
mpc.bus = [
    30  2  10  0  0  0  1  1  12  230  1  1.1  0.9;
    10  3   0  0  0  0  1  1  12  230  1  1.1  0.9;
    20  2  20  0  0  0  1  1  12  230  1  1.1  0.9;
];
mpc.gen = [
    10  20  0  50  -50  1  100  1  100  0;
    20   5  0  50  -50  1  100  1  100  0;
    30   5  0  50  -50  1  100  1  100  0;
];
mpc.branch = [
    10  30  0  0.1  0  0  0  0  0  0  1  -360  360;
    20  10  0  0.2  0  0  0  0  0  0  1  -360  360;
    30  20  0  1.0  0  0  0  0  0  0  0  -360  360;
];
